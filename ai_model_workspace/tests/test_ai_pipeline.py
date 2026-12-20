#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ 43 bài kiểm thử tự động cho khối AI phát hiện té ngã (Jetson Nano Python 3.6.9):
kiểm tra trích xuất 17 khớp, FSM (T_LIE, plank, bàn trà, bàn giao ID), giao tiếp SPI 6-byte,
ONNX Opset-12, 1D-TCN NumPy, tính toàn vẹn tập dữ liệu và gói deploy Jetson.
"""

import ast
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import cv2
import numpy as np
import onnx
import torch

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.fall_fsm import SpatiotemporalFallFSM, resolve_bed_polygons_px
from src.features_17kp import (
    COCO_L_HIP,
    COCO_L_SHOULDER,
    COCO_L_WRIST,
    COCO_NUM_KEYPOINTS,
    COCO_R_HIP,
    COCO_R_SHOULDER,
    COCO_R_WRIST,
    SHOULDER_INDICES,
    is_plank_arm_propped,
    normalized_drop_velocity,
    normalized_motion_energy,
    torso_inclination_deg,
    weighted_joint_center,
)
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pipeline_runner import draw_hud, format_stm32_status
from src.pose_tracker import PoseTrackerEngine, TrackedPerson, _CudartRuntime
from src.preprocessing import AdaptiveNightIREnhancer, CameraEgoMotionGuard, SkeletonKalmanPreprocessor
from src.spi_master_driver import JetsonSPIMaster
from src.spi_packet import MISO_FLAG_ACK_RECEIVED, crc8_0x07, pack_mosi_frame, verify_miso_frame
from src.temporal_seq_net import CausalFallTCN, NUM_CHANNELS, OnlineCausalTCNPredictor, SEQ_WIN_FRAMES
from src.video_ingest import LowLatencyVideoStream, build_ezviz_rtsp_url, build_jetson_nvdec_gstreamer_pipelines


def _pose(
    tid: int,
    t: float,
    angle_deg: float,
    ar: float,
    uy: float = 200.0,
    h: float = 200.0,
    cx: float = 250.0,
    hy: float = 320.0,
    jit: float = 0.0,
    det_conf: float = 0.95,
    kp_conf: float = 0.95,
) -> TrackedPerson:
    kps = np.zeros((COCO_NUM_KEYPOINTS, 3), dtype=np.float32)
    kps[:, 2] = kp_conf
    rad = math.radians(angle_deg)
    dx, dy = 0.45 * h * math.sin(rad), 0.45 * h * math.cos(rad)
    kps[COCO_L_HIP, :2] = [cx, hy]
    kps[COCO_R_HIP, :2] = [cx, hy]
    kps[COCO_L_SHOULDER, :2] = [cx + dx, hy - dy]
    kps[COCO_R_SHOULDER, :2] = [cx + dx, hy - dy]
    kps[0, :2] = [cx + dx, uy]
    for i in range(1, COCO_NUM_KEYPOINTS):
        if i not in (COCO_L_HIP, COCO_R_HIP, COCO_L_SHOULDER, COCO_R_SHOULDER):
            kps[i, :2] = [cx + jit, hy + jit]
    w = ar * h
    return TrackedPerson(tid, (cx - 0.5 * w, hy - 0.5 * h, cx + 0.5 * w, hy + 0.5 * h), kps, det_conf, t)


def _audit_python36_edge_runtime_ast(ws_root: Path) -> Tuple[bool, List[str]]:
    """Quét AST tĩnh toàn bộ các module chạy trên Jetson Nano đảm bảo 100% tương thích Python 3.6.9."""
    edge_files = [
        "src/config_loader.py",
        "src/features_17kp.py",
        "src/preprocessing.py",
        "src/pose_tracker.py",
        "src/fall_fsm.py",
        "src/temporal_seq_net.py",
        "src/hybrid_fall_classifier.py",
        "src/online_fall_engine.py",
        "src/spi_packet.py",
        "src/spi_master_driver.py",
        "src/video_ingest.py",
        "src/pipeline_runner.py",
    ]
    violations = []  # type: List[str]
    named_expr_cls = getattr(ast, "NamedExpr", None)

    for rel in edge_files:
        p = ws_root / rel
        src_txt = p.read_text(encoding="utf-8")
        tree = ast.parse(src_txt, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    for alias in node.names:
                        if alias.name == "annotations":
                            violations.append("{}: uses Py3.7+ future annotations".format(rel))
                if node.module == "dataclasses":
                    violations.append("{}: imports Py3.7+ stdlib dataclasses".format(rel))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "dataclasses":
                        violations.append("{}: imports Py3.7+ stdlib dataclasses".format(rel))
            elif named_expr_cls is not None and isinstance(node, named_expr_cls):
                violations.append("{}: uses Py3.8+ walrus operator :=".format(rel))
    return len(violations) == 0, violations


def run_tests() -> int:
    cfg = load_fall_ai_config()
    checks = []
    dt = 1.0 / 15.0

    def assert_case(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))
        print("  [{}] {}".format("PASS" if ok else "FAIL", name))

    # 01..05
    assert_case(
        "01. Tách biệt đường dẫn: Trọng số nằm trong models/weights/, không trộn vào src/",
        "models" in cfg.model.pose_weights and "src" not in Path(cfg.model.pose_weights).parts,
    )
    f6 = pack_mosi_frame(0x10, 1, 5)
    m6 = [0x5A, 1, 1, 0, crc8_0x07(bytes([0x5A, 1, 1, 0])), 0xA5]
    assert_case(
        "02. Chuẩn CRC-8 (0x07 -> 0xF4) & Khung SPI 6-byte",
        crc8_0x07(b"123456789") == 0xF4 and len(f6) == 6 and verify_miso_frame(m6),
    )

    k_occ = np.zeros((COCO_NUM_KEYPOINTS, 3), dtype=np.float32)
    k_occ[COCO_L_SHOULDER] = [0.0, 0.0, 0.10]
    k_occ[COCO_R_SHOULDER] = [260.0, 190.0, 0.92]
    c_sh = weighted_joint_center(k_occ, SHOULDER_INDICES)
    assert_case("03. Chống kéo lệch tâm vai khi 1 bên khuất (c < 0.35)", c_sh is not None and abs(c_sh[0] - 260.0) < 1e-4)

    vy_3m = normalized_drop_velocity([100.0, 250.0], [300.0, 300.0], [0.0, 0.333], 1)
    vy_9m = normalized_drop_velocity([100.0, 150.0], [100.0, 100.0], [0.0, 0.333], 1)
    p3a, p3b = _pose(1, 0.0, 0.0, 0.4, h=300.0, jit=0.0), _pose(1, 0.066, 0.0, 0.4, h=300.0, jit=3.0)
    p9a, p9b = _pose(2, 0.0, 0.0, 0.4, h=100.0, jit=0.0), _pose(2, 0.066, 0.0, 0.4, h=100.0, jit=1.0)
    e3 = normalized_motion_energy(p3a.keypoints_xyc, p3b.keypoints_xyc, p3b.bbox_xyxy)
    e9 = normalized_motion_energy(p9a.keypoints_xyc, p9b.keypoints_xyc, p9b.bbox_xyxy)
    assert_case("04. Bất biến khoảng cách 3m vs 9m cho cả v_y và E_motion", abs(vy_3m - vy_9m) < 1e-4 and abs(e3 - e9) < 1e-4)

    inv_angle = torso_inclination_deg((330.0, 360.0), (310.0, 310.0))
    assert_case("05. Góc trục thân 0°..180° bắt chuẩn ca ngã chúc đầu thấp hơn hông (> 90°)", inv_angle > 110.0)

    # 06: Multi-person FSM v5
    fsm = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=3.0), cfg.spi)
    got_fall, early_up, final_up = False, False, False
    for step_i in range(int(9.5 * 15)):
        t = step_i * dt
        p1 = _pose(1, t, 5.0, 0.38, uy=140.0, cx=180.0) if (t < 1.0 or t >= 5.2) else (
            _pose(1, t, 5.0 + 80.0 * ((t - 1.0) / 0.35), 0.38 + 1.8 * ((t - 1.0) / 0.35), uy=140.0 + 180.0 * ((t - 1.0) / 0.35), cx=180.0)
            if t < 1.35 else _pose(1, t, 85.0, 2.2, uy=320.0, h=95.0, cx=180.0)
        )
        p2 = _pose(2, t, 5.0, 0.38, uy=140.0, cx=350.0) if (t < 1.0 or t >= 7.2) else (
            _pose(2, t, 5.0 + 80.0 * ((t - 1.0) / 0.35), 0.38 + 1.8 * ((t - 1.0) / 0.35), uy=140.0 + 180.0 * ((t - 1.0) / 0.35), cx=350.0)
            if t < 1.35 else _pose(2, t, 85.0, 2.2, uy=320.0, h=95.0, cx=350.0)
        )
        out = fsm.step([p1, p2], t)
        if out.cmd_byte == cfg.spi.cmd_fall_confirmed:
            got_fall = True
        if out.cmd_byte == cfg.spi.cmd_person_up:
            if t < 8.0:
                early_up = True
            else:
                final_up = True
    assert_case("06. FSM v5 Đa người: Phát FALL_CONFIRMED sau T_LIE & chỉ phát PERSON_UP khi cả 2 đứng dậy", got_fall and (not early_up) and final_up)

    # 07: Default empty Bed ROI (tránh vùng mù ẩn phòng mới) + Smart 2-Point Bed ROI bất biến độ phân giải
    demo_bed_polys = (((0.672, 0.458), (0.969, 0.458), (0.969, 0.917), (0.672, 0.917)),)
    p_360 = resolve_bed_polygons_px(demo_bed_polys, (640, 360))
    p_2k = resolve_bed_polygons_px(demo_bed_polys, (2304, 1296))
    kin_with_bed = clone_cfg(cfg.kinematics, bed_exclusion_polygons=demo_bed_polys, t_lie_sec=2.0)
    fsm_sleep = SpatiotemporalFallFSM(kin_with_bed, cfg.spi)
    fp_bed = False
    for step_i in range(90):
        t = step_i * dt
        r = min(1.0, max(0.0, (t - 0.5) / 0.3))
        p_bed = _pose(1, t, 85.0 * r, 0.4 + 1.8 * r, uy=180.0 + 70.0 * r, cx=512.0, hy=252.0)
        if fsm_sleep.step([p_bed], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            fp_bed = True
    # Smart 2-Point Bed ROI: Ngã văng nửa người (vai/đầu) ra ngoài sàn cạnh giường -> VẪN PHẢI BẮT NGÃ!
    fsm_edge_fall = SpatiotemporalFallFSM(kin_with_bed, cfg.spi)
    edge_fall_caught = False
    for step_i in range(int(4.2 * 15)):
        t = step_i * dt
        r = min(1.0, max(0.0, (t - 0.5) / 0.35))
        p_edge = _pose(1, t, 86.0 * r, 0.42 + 1.65 * r, uy=120.0 + 185.0 * r, h=200.0 - 115.0 * r, cx=425.0 - 50.0 * r, hy=260.0 + 25.0 * r)
        # Đặt khớp hông chớm trong đa giác giường (x=450, y=285) nhưng vai nằm hẳn ngoài sàn (x=370, y=305)
        if r > 0.9:
            p_edge.keypoints_xyc[COCO_L_HIP] = [448.0, 285.0, 0.90]
            p_edge.keypoints_xyc[COCO_R_HIP] = [454.0, 285.0, 0.90]
            p_edge.keypoints_xyc[COCO_L_SHOULDER] = [368.0, 305.0, 0.90]
            p_edge.keypoints_xyc[COCO_R_SHOULDER] = [374.0, 305.0, 0.90]
        if fsm_edge_fall.step([p_edge], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            edge_fall_caught = True
    assert_case(
        "07. Mặc định Bed ROI rỗng + Smart 2-Point Bed ROI bất biến độ phân giải & không nuốt ngã cạnh giường",
        len(cfg.kinematics.bed_exclusion_polygons) == 0
        and (not fp_bed)
        and edge_fall_caught
        and p_360[0][2][1] <= 360.0
        and p_2k[0][2][0] > 1800.0,
    )

    # 08: Spatial Impact Handover across ID switch (kể cả nhảy ID muộn sau > 2.2s!)
    fsm_idsw = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.5), cfg.spi)
    idsw_confirmed = False
    for step_i in range(int(5.0 * 15)):
        t = step_i * dt
        if t < 0.6:
            plist = [_pose(1, t, 4.0, 0.38, uy=140.0, h=220.0, cx=260.0)]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            plist = [_pose(1, t, 4.0 + 80.0 * r, 0.38 + 1.6 * r, uy=140.0 + 185.0 * r, h=220.0 - 110.0 * r, cx=260.0)]
        elif t < 2.8:
            plist = [_pose(1, t, 84.0, 2.1, uy=325.0, h=100.0, cx=262.0)]
        elif t < 3.0:
            plist = []
        else:
            # ByteTrack nhảy sang ID=7 ở t=3.0s (2.05s sau va chạm!)
            plist = [_pose(7, t, 84.0, 2.1, uy=325.0, h=100.0, cx=268.0)]
        if fsm_idsw.step(plist, t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            idsw_confirmed = True
    assert_case("08. Spatial Impact Handover mở rộng (6.5s): Không mất bộ đếm T_LIE khi nhảy ID muộn", idsw_confirmed)

    # 09: Zombie Fallen-ID Bug Fix
    fsm_zom = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    zom_fell, zom_cleared = False, False
    for step_i in range(int(7.0 * 15)):
        t = step_i * dt
        if t < 0.5:
            pl = [_pose(1, t, 4.0, 0.38, uy=140.0, h=220.0, cx=240.0)]
        elif t < 0.85:
            r = (t - 0.5) / 0.35
            pl = [_pose(1, t, 4.0 + 80.0 * r, 0.38 + 1.7 * r, uy=140.0 + 180.0 * r, h=220.0 - 110.0 * r, cx=240.0)]
        elif t < 3.6:
            pl = [_pose(1, t, 85.0, 2.1, uy=320.0, h=100.0, cx=240.0)]
        else:
            pl = [_pose(9, t, 5.0, 0.38, uy=145.0, h=215.0, cx=248.0)]
        dec_z = fsm_zom.step(pl, t)
        if dec_z.cmd_byte == cfg.spi.cmd_fall_confirmed:
            zom_fell = True
        if dec_z.cmd_byte == cfg.spi.cmd_person_up:
            zom_cleared = True
    assert_case("09. Sửa lỗi Zombie Fallen-ID: Tự phát PERSON_UP khi người ngã đứng dậy dưới Track ID mới", zom_fell and zom_cleared)

    # 10: Anatomical Human Gate
    fsm_pet = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    pet_fp = False
    for step_i in range(65):
        t = step_i * dt
        r = min(1.0, max(0.0, (t - 0.3) / 0.25))
        p_pet = _pose(1, t, 85.0 * r, 0.8 + 1.4 * r, uy=220.0 + 120.0 * r, h=80.0, det_conf=0.28, kp_conf=0.15)
        if fsm_pet.step([p_pet], t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            pet_fp = True
    assert_case("10. Anatomical Human Gate: Chặn báo giả 100% khi thú cưng / chăn gối rơi độ tin cậy thấp", not pet_fp)

    # 11: An toàn che khuất bàn ghế: (a) KHÔNG đoán mò khi khuất hẳn sau bàn (0% FP); (b) Bắt chuẩn khi thân trên nằm rõ sau bàn thấp
    fsm_ghost = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    ghost_fp = False
    for step_i in range(int(4.2 * 15)):
        t = step_i * dt
        if t < 0.6:
            p_g = _pose(1, t, 4.0, 0.55, uy=130.0, h=190.0, cx=300.0)
            p_g.keypoints_xyc[11:, 2] = 0.02
            pl = [p_g]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            p_g = _pose(1, t, 4.0 + 45.0 * r, 0.55 + 0.35 * r, uy=130.0 + 160.0 * r, h=190.0 - 90.0 * r, cx=300.0)
            p_g.keypoints_xyc[11:, 2] = 0.02
            pl = [p_g]
        else:
            pl = []
        if fsm_ghost.step(pl, t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            ghost_fp = True

    fsm_tbl = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    tbl_confirmed = False
    for step_i in range(int(4.2 * 15)):
        t = step_i * dt
        if t < 0.6:
            p_t = _pose(1, t, 4.0, 0.55, uy=130.0, h=190.0, cx=300.0)
            p_t.keypoints_xyc[11:, 2] = 0.02
            pl = [p_t]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            p_t = _pose(1, t, 4.0 + 75.0 * r, 0.55 + 1.0 * r, uy=130.0 + 165.0 * r, h=190.0 - 95.0 * r, cx=300.0)
            p_t.keypoints_xyc[11:, 2] = 0.02
            pl = [p_t]
        else:
            p_t = _pose(1, t, 80.0, 1.55, uy=295.0, h=95.0, cx=300.0)
            p_t.keypoints_xyc[11:, 2] = 0.02
            pl = [p_t]
        if fsm_tbl.step(pl, t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            tbl_confirmed = True
    assert_case("11. Che khuất bàn ghế an toàn: 0% đoán mò khi mất hình & bắt chuẩn khi thân trên nằm rõ", (not ghost_fp) and tbl_confirmed)

    # 12: AdaptiveNightIREnhancer & Kalman
    enh = AdaptiveNightIREnhancer()
    bright_img = np.full((360, 640, 3), 150, dtype=np.uint8)
    bright_img[:, :320] = (110, 160, 190)
    _, ir_b, bl_b, _, _ = enh.process(bright_img)
    dark_ir = np.random.default_rng(1).integers(8, 35, size=(360, 640), dtype=np.uint8)
    dark_bgr = cv2.cvtColor(dark_ir, cv2.COLOR_GRAY2BGR)
    _, ir_d, bl_d, _, _ = enh.process(dark_bgr)
    kal = SkeletonKalmanPreprocessor()
    kp_init = np.ones((17, 3), dtype=np.float32) * 100.0
    kp_init[:, 2] = 0.90
    _ = kal.update(1, kp_init)
    kp_drop = kp_init.copy()
    kp_drop[5, 2] = 0.02
    kp_rec = kal.update(1, kp_drop)
    ft_weights = cfg.workspace_root / "models" / "weights" / "yolov8n-pose-gen3-ft.pt"
    assert_case(
        "12. Tiền xử lý IR Thích ứng + Kalman Nội suy Khớp + Trọng số Tinh chỉnh yolov8n-pose-gen3-ft.pt",
        (not ir_b) and ir_d and enh.adaptive_det_conf(0.35, ir_d, bl_d) <= 0.21 and kp_rec[5, 2] >= 0.20 and ft_weights.exists(),
    )

    # 13: CameraEgoMotionGuard
    guard = CameraEgoMotionGuard()
    rng_g = np.random.default_rng(5)
    bg_tex = rng_g.integers(40, 200, size=(520, 640, 3), dtype=np.uint8)
    bg_tex = cv2.GaussianBlur(bg_tex, (9, 9), 2.0)
    fsm_ptz = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    ptz_fp, detected_pan = False, False
    for step_i in range(60):
        t = step_i * dt
        y_off = min(120, max(0, (step_i - 10) * 12))
        fr_pan = bg_tex[120 - y_off : 480 - y_off, :, :]
        dx_bg, dy_bg, is_pan = guard.update(fr_pan)
        if is_pan:
            detected_pan = True
        p_pan = _pose(1, t, 75.0 if step_i >= 15 else 10.0, 1.4 if step_i >= 15 else 0.45, uy=150.0 + y_off, h=140.0)
        if fsm_ptz.step([p_pan], t, frame_size=(640, 360), cam_shift_xy=(dx_bg, dy_bg), is_camera_panning=is_pan).cmd_byte == cfg.spi.cmd_fall_confirmed:
            ptz_fp = True
    assert_case("13. CameraEgoMotionGuard: Phát hiện xoay mô-tơ PTZ & chặn 100% báo động giả do trôi nền", detected_pan and (not ptz_fp))

    # 14: EZVIZ C6N Pro 2K + Jetson NVDEC GStreamer H.264/H.265 pipelines
    ezviz_url = build_ezviz_rtsp_url("192.168.1.50", "ABCDEF", substream=True)
    gst_pipes = build_jetson_nvdec_gstreamer_pipelines(ezviz_url, 640, 360)
    with tempfile.TemporaryDirectory() as tmp_d14:
        vid_2k = Path(tmp_d14) / "smoke_ezviz_2k_20fps.mp4"
        vw_2k = cv2.VideoWriter(str(vid_2k), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (2304, 1296))
        dummy_2k = np.zeros((1296, 2304, 3), dtype=np.uint8)
        for _ in range(4):
            vw_2k.write(dummy_2k)
        vw_2k.release()
        ez_stream = LowLatencyVideoStream(str(vid_2k), width=640, height=360, preserve_aspect=True)
        ok_start = ez_stream.start()
        ok0, fr0, t0 = ez_stream.read_timed()
        ok1, fr1, t1 = ez_stream.read_timed()
        ez_stream.stop()
    assert_case(
        "14. EZVIZ C6N Pro 2K (16:9 640×360) & Jetson NVDEC GStreamer (H.264 + H.265/HEVC)",
        ezviz_url == "rtsp://admin:ABCDEF@192.168.1.50:554/Streaming/Channels/102"
        and len(gst_pipes) == 3 and "rtph264depay" in gst_pipes[0] and "rtph265depay" in gst_pipes[1]
        and ok_start and ok0 and ok1 and fr0 is not None and fr0.shape[:2] == (360, 640) and abs((t1 - t0) - 0.05) < 1e-3,
    )

    # 15: SPI Closed-Loop State Reconciliation on bit-flip corruption (MISO Byte[3]=0x00, no ACK_SEQ needed!)
    spi_drv = JetsonSPIMaster(use_hardware=False, corrupt_every_n_loopback=1)
    r0 = spi_drv.send_ai_decision(0x10, 1, has_active_fall=True)
    spi_drv._virtual_stm32._inject_corrupt_every_n = 0
    _ = spi_drv.send_ai_decision(0x01, 2, has_active_fall=True)
    r2 = spi_drv.send_ai_decision(0x01, 2, has_active_fall=True)
    r3 = spi_drv.send_ai_decision(0x01, 2, has_active_fall=True)
    spi_drv.close()
    assert_case(
        "15. JetsonSPIMaster + Loopback STM32: Tự phát lặp khi nhiễu đảo bit & đồng bộ chuẩn STATE=WAIT_30S (Byte[3]=0x00)",
        r0.mosi_frame[1] == 0x10 and r2.mosi_frame[1] == 0x10 and r3.stm32_state == 1 and r3.miso_frame[3] == 0x00,
    )

    # 16: Zero Data Leakage on URFD splits
    with open(str(cfg.workspace_root / "data" / "splits" / "urfd_real_splits.json"), "r", encoding="utf-8") as f:
        usp = json.load(f)
    s_tr, s_va, s_te = {x["seq_id"] for x in usp["train"]}, {x["seq_id"] for x in usp["val"]}, {x["seq_id"] for x in usp["test"]}
    assert_case(
        "16. Tập 70 Video Người Thật URFD: Chia cố định Train/Val/Test độc lập hoàn toàn (0% rò rỉ dữ liệu)",
        len(s_tr) + len(s_va) + len(s_te) == 70 and not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te),
    )

    # 17: CausalFallTCN strict causality
    tcn = CausalFallTCN(in_ch=NUM_CHANNELS, hidden=32).eval()
    x_a = torch.randn(1, NUM_CHANNELS, SEQ_WIN_FRAMES)
    x_b = x_a.clone()
    x_b[:, :, -1] += 50.0
    with torch.no_grad():
        h_a = tcn.b3(tcn.b2(tcn.b1(x_a)))[:, :, :-1]
        h_b = tcn.b3(tcn.b2(tcn.b1(x_b)))[:, :, :-1]
    assert_case(
        "17. Mạng CausalFallTCN: Đảm bảo tính nhân quả tuyệt đối (tương lai không rò rỉ về quá khứ)",
        float(torch.max(torch.abs(h_a - h_b)).item()) < 1e-5,
    )

    # 18: So sánh kết quả stress benchmark bản mới vs baseline cũ
    stress_json = cfg.workspace_root / "experiments" / "results" / "gen2_vs_gen3_realworld_stress_results.json"
    if stress_json.exists():
        sj = json.loads(stress_json.read_text(encoding="utf-8"))
        g2_ir = sj["gen2"]["2_night_ir_lowlight"]["Gen2_Online_FSM_only"]["F1"]
        g5_ir = sj["gen3"]["2_night_ir_lowlight"]["Gen3_Online_Hardened"]["F1"]
        g2_ptz_far = sj["gen2"]["5_ptz_camera_tilt"]["Gen2_Offline_Hybrid"]["FAR"]
        g5_ptz_far = sj["gen3"]["5_ptz_camera_tilt"]["Gen3_Online_Hardened"]["FAR"]
        assert_case(
            "18. So sánh bản mới vs baseline: Đêm IR F1 ({:.2f}->{:.2f}) & PTZ FAR ({:.1f}%->{:.1f}%)".format(
                g2_ir, g5_ir, g2_ptz_far * 100, g5_ptz_far * 100
            ),
            g5_ir > g2_ir + 0.50 and g5_ptz_far < g2_ptz_far,
        )
    else:
        assert_case("18. So sánh bản mới vs baseline", False)

    # 19: ONNX Jetson Opset-12 & IR<=7 check
    onnx_file = Path(cfg.model.pose_onnx_weights)
    om_chk = onnx.load(str(onnx_file)) if onnx_file.exists() else None
    opset_v = om_chk.opset_import[0].version if om_chk is not None else -1
    ir_v = om_chk.ir_version if om_chk is not None else 99
    assert_case(
        "19. Chuẩn ONNX cho TensorRT 8.2.1 trên Jetson Nano (IR={} <= 7, Opset={} == 12, size > 10 MB)".format(ir_v, opset_v),
        onnx_file.exists() and onnx_file.stat().st_size > 10_000_000 and ir_v <= 7 and opset_v == 12,
    )

    # 20: Chạy thử toàn pipeline Edge Runtime (ONNX Opset-12 + ByteTrack NumPy + NumPy TCN)
    sample_img = cfg.workspace_root / "reproduce_baseline" / "outputs" / "sample_people_bus.jpg"
    img = cv2.resize(cv2.imread(str(sample_img)), (640, 360))
    from src.pipeline_runner import run_video_pipeline

    with tempfile.TemporaryDirectory() as tmp_d20:
        vid_in = Path(tmp_d20) / "smoke_bus_12f.mp4"
        vid_out = Path(tmp_d20) / "smoke_bus_hud.mp4"
        json_out = Path(tmp_d20) / "pipeline_smoke_events.json"
        vw = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
        for _ in range(12):
            vw.write(img)
        vw.release()
        rc = run_video_pipeline(str(vid_in), str(vid_out), str(json_out), weights_override=str(onnx_file), prefer_edge_runtime=True)
        meta_out = json.loads(json_out.read_text(encoding="utf-8")) if json_out.exists() else {}
        e2e_ok = rc == 0 and vid_out.exists() and meta_out.get("pose_backend") == "onnx_standalone"
    assert_case("20. Chạy thử pipeline Edge Runtime (ONNX Opset-12 + ByteTrack + NumPy TCN -> MP4 + JSON)", e2e_ok)

    # 21: Sign-Constrained Weights & Pain-Tolerant T_LIE
    hyb_g5_p = Path(cfg.model.hybrid_json_weights)
    sign_ok = False
    if hyb_g5_p.exists():
        hg5 = json.loads(hyb_g5_p.read_text(encoding="utf-8"))
        w_g5 = hg5["weights"]
        sign_ok = (w_g5[0] > 0.0) and (w_g5[6] <= 1e-9) and (w_g5[8] <= 1e-9) and (w_g5[10] >= -1e-9)

    fsm_pain = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=3.0), cfg.spi)
    pain_confirmed = False
    for step_i in range(int(5.2 * 15)):
        t = step_i * dt
        if t < 0.6:
            pl_p = [_pose(1, t, 5.0, 0.38, uy=140.0, h=210.0, cx=260.0, hy=310.0)]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            pl_p = [_pose(1, t, 5.0 + 80.0 * r, 0.38 + 1.6 * r, uy=140.0 + 175.0 * r, h=210.0 - 110.0 * r, cx=260.0, hy=310.0 + 40.0 * r)]
        else:
            writhing = 18.0 if (step_i % 2 == 0) else -18.0
            pl_p = [_pose(1, t, 84.0, 2.0, uy=315.0, h=100.0, cx=262.0, hy=350.0, jit=writhing)]
        if fsm_pain.step(pl_p, t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            pain_confirmed = True
    assert_case("21. Chống Học vẹt Dấu Vật lý (Sign-Constrained Weights) & Dung sai Cựa quậy Đau đớn T_LIE=3.0s", sign_ok and pain_confirmed)

    # 22: Zero-Shot GMDCSA-24 Validation (kể cả đường chạy Standalone ONNX Opset-12 E2E, 0% tinh chỉnh trên tập ngoài!)
    gmd_json = cfg.workspace_root / "experiments" / "results" / "gmdcsa24_external_validation.json"
    if gmd_json.exists():
        gj = json.loads(gmd_json.read_text(encoding="utf-8"))
        gmd_m = gj["Gen3_1_Unified_Online_No_EOF_Hold"]
        gmd_f1 = gmd_m["F1"]
        gmd_far = gmd_m["FAR"]
        onnx_e2e_m = gj.get("Jetson_Standalone_ONNX_Opset12_E2E_No_EOF_Hold") or {}
        onnx_f1 = onnx_e2e_m.get("F1", 0.0)
        onnx_far = onnx_e2e_m.get("FAR", 1.0)
        assert_case(
            "22. Kiểm định Zero-Shot GMDCSA-24 (N={}, No-EOF): Unified F1={:.2f} (FAR={:.0f}%) | ONNX E2E F1={:.2f} (FAR={:.0f}%)".format(
                gj["total_videos"], gmd_f1, gmd_far * 100, onnx_f1, onnx_far * 100
            ),
            gj["total_videos"] >= 28 and gmd_f1 >= 0.80 and onnx_f1 >= 0.75 and gmd_far <= 0.08 and onnx_far <= 0.08,
        )
    else:
        assert_case("22. Kiểm định Zero-Shot GMDCSA-24", False)

    # 23: Caregiver Occlusion Guard
    fsm_cg = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    cg_fell, cg_false_cancel = False, False
    for step_i in range(int(6.8 * 15)):
        t = step_i * dt
        p_cg = _pose(2, t, 4.0, 0.38, uy=140.0, h=215.0, cx=(480.0 if t < 3.6 else 245.0), hy=310.0)
        if t < 0.5:
            pl_c = [_pose(1, t, 4.0, 0.38, uy=140.0, h=215.0, cx=240.0, hy=310.0), p_cg]
        elif t < 0.85:
            r = (t - 0.5) / 0.35
            pl_c = [_pose(1, t, 4.0 + 80.0 * r, 0.38 + 1.7 * r, uy=140.0 + 175.0 * r, h=215.0 - 110.0 * r, cx=240.0, hy=310.0 + 40.0 * r), p_cg]
        elif t < 3.6:
            pl_c = [_pose(1, t, 85.0, 2.1, uy=315.0, h=100.0, cx=240.0, hy=350.0), p_cg]
        else:
            pl_c = [p_cg]
        dec_cg = fsm_cg.step(pl_c, t)
        if dec_cg.cmd_byte == cfg.spi.cmd_fall_confirmed:
            cg_fell = True
        if cg_fell and dec_cg.cmd_byte == cfg.spi.cmd_person_up:
            cg_false_cancel = True
    assert_case("23. Caregiver Occlusion Guard: Người nhà đi tới che khuất KHÔNG làm tắt nhầm báo động người ngã", cg_fell and (not cg_false_cancel))

    # 24: Syncope vs Push-up
    fsm_syn = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.5), cfg.spi)
    syn_fell = False
    for step_i in range(int(7.5 * 15)):
        t = step_i * dt
        if t < 1.0:
            p_s = _pose(1, t, 5.0, 0.38, uy=130.0, h=220.0, cx=280.0, hy=300.0)
        elif t < 3.2:
            r = (t - 1.0) / 2.2
            p_s = _pose(1, t, 5.0 + 80.0 * r, 0.38 + 2.0 * r, uy=130.0 + 190.0 * r, h=220.0 - 125.0 * r, cx=280.0, hy=300.0 + 55.0 * r)
        else:
            p_s = _pose(1, t, 85.0, 2.38, uy=320.0, h=95.0, cx=280.0, hy=355.0)
        if fsm_syn.step([p_s], t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            syn_fell = True

    fsm_push = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.5), cfg.spi)
    push_fp = False
    for step_i in range(int(7.0 * 15)):
        t = step_i * dt
        if t < 0.8:
            p_pu = _pose(1, t, 5.0, 0.40, uy=140.0, h=210.0, cx=280.0, hy=300.0)
        else:
            osc_y = 28.0 * math.sin(6.5 * t)
            p_pu = _pose(1, t, 82.0, 2.2, uy=300.0 + osc_y, h=100.0, cx=280.0 + osc_y, hy=340.0 + osc_y, jit=25.0 * math.cos(6.5 * t))
        if fsm_push.step([p_pu], t).cmd_byte == cfg.spi.cmd_fall_confirmed:
            push_fp = True
    assert_case("24. Bắt chuẩn Ngã tụt huyết áp chậm (Syncope vy<0.45) & Chặn báo giả Tập chống đẩy (Push-up)", syn_fell and (not push_fp))

    # 25: LRU GC 24/7 RAM Bound
    kal_gc = SkeletonKalmanPreprocessor(max_cached_tracks=32)
    tcn_gc = OnlineCausalTCNPredictor(cfg.model.tcn_numpy_weights, max_cached_tracks=32)
    dummy_k17 = np.ones((17, 3), dtype=np.float32) * 120.0
    for fake_tid in range(1, 150):
        kal_gc.update(fake_tid, dummy_k17)
        tcn_gc.step_track_prob(fake_tid, np.zeros(NUM_CHANNELS, dtype=np.float32))
    trk_eng = PoseTrackerEngine(cfg.model.pose_weights, load_model=False)
    trk_eng.set_det_conf(0.19)
    assert_case(
        "25. Chống rò rỉ RAM 24/7 (LRU Track GC <= 32 tracks sau 150 ID) & Setter det_conf chuẩn xác",
        kal_gc.cached_track_count <= 32 and tcn_gc.cached_track_count <= 32 and abs(trk_eng.det_conf - 0.19) < 1e-6,
    )

    # 26 & 30: Closed-Loop SPI IWDG Recovery VS User ACK Button (MISO_FLAG_ACK_RECEIVED = 0x04, Fix BUG-G5-05!)
    spi_cl = JetsonSPIMaster(use_hardware=False)
    _ = spi_cl.send_ai_decision(0x10, 1, has_active_fall=True)
    _ = spi_cl.send_ai_decision(0x01, 2, has_active_fall=True)
    spi_cl._virtual_stm32.simulate_iwdg_brownout_reset()
    recovered_alert = False
    for _ in range(8):
        rec_cl = spi_cl.send_ai_decision(0x01, 2, has_active_fall=True)
        if rec_cl.stm32_state == 1:
            recovered_alert = True
    assert_case("26. Closed-Loop SPI: Tự động khôi phục STATE=ALERT khi STM32 bị sụt áp reset IWDG giữa ca ngã", recovered_alert)

    # 27: Static AST Audit for Python 3.6.9 compatibility across all 12 runtime modules in src/
    py36_ok, py36_errs = _audit_python36_edge_runtime_ast(cfg.workspace_root)
    if not py36_ok:
        print("    AST Violations:", py36_errs)
    assert_case("27. Kiểm toán AST tĩnh Python 3.6.9 (0 dataclasses, 0 future annotations, 0 walrus) cho 12 file src/", py36_ok)

    # 28: Numerical parity between PyTorch CausalFallTCN (.pt) and Pure-NumPy NumpyCausalFallTCN (.npz)
    tcn_pt_path = cfg.workspace_root / "models" / "checkpoints" / "causal_fall_tcn_gen3.pt"
    ckpt_pt = torch.load(str(tcn_pt_path), map_location="cpu", weights_only=True)
    pt_net = CausalFallTCN(in_ch=NUM_CHANNELS, hidden=32)
    pt_net.load_state_dict(ckpt_pt["state_dict"])
    pt_net.eval()
    np_pred = OnlineCausalTCNPredictor(cfg.model.tcn_numpy_weights)
    rng_t = np.random.default_rng(99)
    x_rand = rng_t.normal(0.0, 1.0, size=(8, NUM_CHANNELS, SEQ_WIN_FRAMES)).astype(np.float32)
    with torch.no_grad():
        xn_pt = (torch.from_numpy(x_rand) - ckpt_pt["mean"]) / ckpt_pt["std"]
        prob_pt = torch.sigmoid(pt_net(xn_pt)).numpy()
    prob_np = np_pred._infer_probs_np(x_rand)
    max_tcn_diff = float(np.max(np.abs(prob_pt - prob_np)))
    assert_case(
        "28. Độ khớp tuyệt đối Pure-NumPy CausalTCN (.npz) vs PyTorch (.pt): max_diff={:.2e} < 1e-5".format(max_tcn_diff),
        max_tcn_diff < 1e-5,
    )

    # 29: Standalone ONNX Opset-12 Decoding + Two-Stage ByteTrackerNumpy (0 Ultralytics, cứu cả frame conf thấp 0.17!)
    edge_pose = PoseTrackerEngine(str(onnx_file), det_conf_thresh=0.25, prefer_edge_runtime=True)
    d_f1 = edge_pose.infer_frame(img, 0.0)
    low_rescue_dets = [(p.bbox_xyxy, p.keypoints_xyc, 0.17) for p in d_f1]
    d_f2 = edge_pose.infer_frame(img, 0.066, precomputed_dets=low_rescue_dets)
    ids_f1 = {p.track_id for p in d_f1}
    ids_f2 = {p.track_id for p in d_f2}
    assert_case(
        "29. Giải mã ONNX Opset-12 Độc lập + ByteTrack 2 tầng (0 Ultralytics): bắt {} người & cứu Track conf=0.17".format(len(d_f1)),
        edge_pose.backend_type == "onnx_standalone" and len(d_f1) >= 2 and ids_f1 == ids_f2,
    )

    # 30: Verify MISO_FLAG_ACK_RECEIVED = 0x04 (b2 SPEC) Episode ACK Latch NEVER re-triggers siren after PB1 / SMS ACK!
    spi_ack = JetsonSPIMaster(use_hardware=False)
    _ = spi_ack.send_ai_decision(0x10, 1, has_active_fall=True)
    _ = spi_ack.send_ai_decision(0x01, 2, has_active_fall=True)
    spi_ack._virtual_stm32.simulate_user_ack_button()  # Bật bit 0x04 (b2), về STATE=0 (IDLE)
    retriggered_after_ack = False
    for _ in range(15):
        r_ack = spi_ack.send_ai_decision(0x01, 2, has_active_fall=True)
        if r_ack.mosi_frame[1] == 0x10 or r_ack.stm32_state != 0:
            retriggered_after_ack = True
    # Khi nạn nhân đã đứng dậy (has_active_fall=False), chốt _episode_acked phải tự mở khóa cho ca sau
    _ = spi_ack.send_ai_decision(0x11, 0, has_active_fall=False)
    spi_ack.close()
    assert_case(
        "30. Chuẩn cờ ACK_RECEIVED=0x04 (b2 SPEC) & Episode Latch: Bấm PB1 tắt còi KHÔNG bị bật nhầm lại",
        MISO_FLAG_ACK_RECEIVED == 0x04 and (not retriggered_after_ack) and (not spi_ack.episode_acked),
    )

    # 31: Bottom-Border Clipped Upright Sitting Veto & Two-Stage Sit-Pause-Recline Guard (Fix BUG-G5-08!)
    fsm_clip = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    clip_fp = False
    for step_i in range(75):
        t = step_i * dt
        if t < 1.0:
            p_cl = _pose(1, t, 4.0, 0.38, uy=120.0, h=220.0, cx=320.0, hy=250.0)
        else:
            # Đi lại gần sát mép dưới camera (hy=315, h=96 -> y2=363 >= 0.965*360!), chân bị cắt mất nên ar=1.65,
            # nhưng vai & hông rõ (kp_conf=0.90) và lưng vẫn ngồi thẳng đứng (angle=14°)!
            p_cl = _pose(1, t, 14.0, 1.65, uy=265.0, h=96.0, cx=320.0, hy=312.0)
        if fsm_clip.step([p_cl], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            clip_fp = True
    assert_case("31. Bottom-Border Upright Spine Veto: Ngồi thẳng lưng sát mép dưới camera (cụt chân) 0% báo giả", not clip_fp)

    # 32: Foreshortened Axial Fall Detection & Unified Engine Zombie-ID Release (Fix BUG-G5-06 & G5-07!)
    eng_uni = OnlineUnifiedFallEngine(clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0)))
    ax_fell, ax_up = False, False
    for step_i in range(int(6.8 * 15)):
        t = step_i * dt
        if t < 0.6:
            pl_a = [_pose(1, t, 4.0, 0.38, uy=95.0, h=210.0, cx=300.0, hy=210.0)]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            pl_a = [_pose(1, t, 4.0 + 22.0 * r, 0.38 + 0.55 * r, uy=95.0 + 140.0 * r, h=210.0 - 115.0 * r, cx=300.0, hy=210.0 + 60.0 * r)]
        elif t < 3.6:
            # Ngã lao dọc trục quang học giữa phòng (y2 = 270+47 = 317 < 347, không chạm biên dưới; ar=0.95 co ngắn phối cảnh!)
            pl_a = [_pose(1, t, 26.0, 0.95, uy=235.0, h=95.0, cx=300.0, hy=270.0)]
        else:
            # Tự đứng dậy dưới Track ID mới = 12 -> OnlineUnifiedFallEngine phải phát PERSON_UP (0x11) sạch sẽ!
            pl_a = [_pose(12, t, 5.0, 0.38, uy=100.0, h=208.0, cx=305.0, hy=212.0)]
        dec_a, _ = eng_uni.step_frame(pl_a, t, frame_size=(640, 360))
        if dec_a.cmd_byte == cfg.spi.cmd_fall_confirmed:
            ax_fell = True
        if ax_fell and dec_a.cmd_byte == cfg.spi.cmd_person_up:
            ax_up = True
    assert_case("32. Bắt chuẩn Ngã dọc trục quang học (Axial Foreshortened) & Giải phóng Zombie-ID trong UnifiedEngine", ax_fell and ax_up)

    # 33: Đi gần mép dưới (>3s) rồi ngã + ngồi thẳng sau bàn trà + khôi phục khi vừa khởi động (Mục 8.3 SPEC)
    fsm_fg = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    fg_fell = False
    for step_i in range(int(7.2 * 15)):
        t = step_i * dt
        if t < 3.6:
            # Đi lại ở tiền cảnh suốt 3.6s (hy=262, h=200 -> y2=362 >= 0.965*360 chạm biên dưới liên tục!)
            p_fg = _pose(1, t, 6.0, 0.42, uy=155.0, h=200.0, cx=260.0 + 10.0 * math.sin(t), hy=262.0)
        elif t < 4.0:
            r = (t - 3.6) / 0.4
            p_fg = _pose(1, t, 6.0 + 78.0 * r, 0.42 + 1.6 * r, uy=155.0 + 135.0 * r, h=200.0 - 105.0 * r, cx=260.0, hy=262.0 + 30.0 * r)
        else:
            p_fg = _pose(1, t, 84.0, 2.02, uy=290.0, h=95.0, cx=260.0, hy=292.0)
        if fsm_fg.step([p_fg], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            fg_fell = True

    fsm_tbl = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    tbl_fp = False
    for step_i in range(75):
        t = step_i * dt
        if t < 1.0:
            p_tb = _pose(1, t, 5.0, 0.42, uy=90.0, h=190.0, cx=300.0, hy=185.0)
        else:
            # Ngồi sau bàn trà giữa phòng (y2 = 220+50 = 270 < 347, chân khuất nên ar=1.45, nhưng lưng thẳng 12°!)
            p_tb = _pose(1, t, 12.0, 1.45, uy=165.0, h=100.0, cx=300.0, hy=220.0)
        if fsm_tbl.step([p_tb], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            tbl_fp = True

    fsm_boot = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0), cfg.spi)
    boot_rec = False
    for step_i in range(int(4.8 * 15)):
        t = step_i * dt
        p_bt = _pose(1, t, 85.0, 2.10, uy=260.0, h=85.0, cx=280.0, hy=270.0)
        if fsm_boot.step([p_bt], t, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
            boot_rec = True
    assert_case("33. Ngã gần mép dưới (>3s) + chặn ngồi sau bàn trà (0% FP) + khôi phục mất điện 8.3 SPEC", fg_fell and (not tbl_fp) and boot_rec)

    # 34: Strict FR-01 100% T_LIE compliance (t_lie=4.0s không bao giờ báo sớm ở < 3.95s) + IR process_periodic throttling
    from src.fall_fsm import PostureState as _PS
    eng_4s = OnlineUnifiedFallEngine(clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=4.0)))
    t_lying_start = None
    fired_at_t = None
    for step_i in range(int(6.2 * 15)):
        t = step_i * dt
        if t < 0.6:
            pl_4 = [_pose(1, t, 5.0, 0.38, uy=130.0, h=210.0, cx=280.0, hy=290.0)]
        elif t < 0.95:
            r = (t - 0.6) / 0.35
            pl_4 = [_pose(1, t, 5.0 + 80.0 * r, 0.38 + 1.8 * r, uy=130.0 + 175.0 * r, h=210.0 - 115.0 * r, cx=280.0, hy=290.0 + 40.0 * r)]
        else:
            pl_4 = [_pose(1, t, 85.0, 2.18, uy=305.0, h=95.0, cx=280.0, hy=330.0)]
        dec_4, _ = eng_4s.step_frame(pl_4, t, frame_size=(640, 360))
        pk_4 = dec_4.persons.get(1)
        if t_lying_start is None and pk_4 is not None and pk_4.state == _PS.LYING_VERIFY:
            t_lying_start = t
        if fired_at_t is None and dec_4.cmd_byte == cfg.spi.cmd_fall_confirmed:
            fired_at_t = t
    enh_per = AdaptiveNightIREnhancer()
    _, ir_p0, _, _, _ = enh_per.process_periodic(bright_img, period_frames=15)
    _, ir_p1, _, _, _ = enh_per.process_periodic(dark_bgr, period_frames=15)
    for _ in range(13):
        enh_per.process_periodic(dark_bgr, period_frames=15)
    _, ir_p15, _, _, _ = enh_per.process_periodic(dark_bgr, period_frames=15)
    lie_span_4s = (fired_at_t - t_lying_start) if (fired_at_t is not None and t_lying_start is not None) else -1.0
    assert_case(
        "34. Khóa chặt 100% T_LIE (4.0s -> chờ đủ {:.2f}s từ khi bắt đầu nằm) & IR process_periodic(15)".format(lie_span_4s),
        lie_span_4s >= 3.93 and (not ir_p0) and (not ir_p1) and ir_p15,
    )

    # 35: Zero-pycuda _CudartRuntime + 30 FPS -> 15 FPS stride sync + HUD STM32 status badge
    with tempfile.TemporaryDirectory() as tmp_d35:
        vid_30 = Path(tmp_d35) / "smoke_30fps.mp4"
        vw_30 = cv2.VideoWriter(str(vid_30), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
        blank_30 = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(10):
            vw_30.write(blank_30)
        vw_30.release()
        st30 = LowLatencyVideoStream(str(vid_30), width=640, height=360, target_fps=15.0)
        ok_s30 = st30.start()
        ok_a, _, ta = st30.read_timed()
        ok_b, _, tb = st30.read_timed()
        stride_30 = st30.file_stride
        st30.stop()
    hud_test = draw_hud(
        blank_30,
        [],
        dec_4,
        cfg.kinematics.bed_exclusion_polygons,
        t_lie_target=2.1,
        backend_tag="tensorrt_fp16",
        fps_live=24.5,
        stm32_state=1,
        stm32_flags=0x01,
        show_key_hints=True,
    )
    # Verify origin/stm32 6-state STATE_RECOVERY (4) is NOT aborted by duplicate 0x11 PERSON_UP retries
    spi_rec = JetsonSPIMaster(use_hardware=False)
    spi_rec._virtual_stm32._state = 4  # STM32_STATE_RECOVERY sending "[AN TOAN]" SMS
    spi_rec._virtual_stm32._next_miso = spi_rec._virtual_stm32._build_miso()
    rec_no_abort = True
    for _ in range(5):
        r_rec = spi_rec.send_ai_decision(cfg.spi.cmd_heartbeat, 1, has_active_fall=False)
        if r_rec.mosi_frame[1] == cfg.spi.cmd_person_up:
            rec_no_abort = False
    assert_case(
        "35. Zero-pycuda _CudartRuntime + 30->15 FPS (stride={}) + HUD STM32 6-State ({}/{}) & Bảo vệ STATE_RECOVERY".format(
            stride_30, format_stm32_status(1, 0x01), format_stm32_status(4, 0x01)
        ),
        hasattr(_CudartRuntime, "memcpy_htod_async")
        and ok_s30 and ok_a and ok_b and stride_30 == 2 and abs((tb - ta) - (2.0 / 30.0)) < 1e-3
        and hud_test.shape == (360, 640, 3)
        and format_stm32_status(1, 0x01) == "WAIT_30S"
        and format_stm32_status(0, 0x04) == "IDLE[ACK]"
        and format_stm32_status(3, 0x01) == "WAIT_ACK"
        and format_stm32_status(4, 0x01) == "RECOVERY"
        and format_stm32_status(5, 0x01) == "EXHAUSTED"
        and rec_no_abort,
    )

    # 36: Multi-person SkeletonKalmanPreprocessor timestamp clock invariance (5 people, 2-frame flicker must NOT reset!)
    kal_mp = SkeletonKalmanPreprocessor()
    kp_p1 = np.ones((17, 3), dtype=np.float32) * 120.0
    kp_p1[:, 2] = 0.90
    for f_i in range(4):
        ts_f = f_i * dt
        kp_move = kp_p1.copy()
        kp_move[:, 0] += f_i * 5.0
        for tid_m in range(1, 6):
            kal_mp.update(tid_m, kp_move, timestamp_sec=ts_f)
    # Frames 4 & 5: Person 1 temporarily missing while Persons 2..5 keep updating (10 calls > old bug threshold 8!)
    for f_i in (4, 5):
        ts_f = f_i * dt
        for tid_m in range(2, 6):
            kal_mp.update(tid_m, kp_p1, timestamp_sec=ts_f)
    # Frame 6 (gap = 0.20s < 0.55s): Person 1 returns with occluded shoulder (conf=0.05) -> Kalman MUST interpolate!
    kp_p1_ret = kp_p1.copy()
    kp_p1_ret[:, 0] += 6 * 5.0
    kp_p1_ret[COCO_L_SHOULDER] = [0.0, 0.0, 0.05]
    out_p1 = kal_mp.update(1, kp_p1_ret, timestamp_sec=6 * dt)
    assert_case(
        "36. Kalman Đa người (5 Track) theo timestamp_sec không reset sớm khi nhấp nháy 2 frame",
        out_p1[COCO_L_SHOULDER, 2] >= 0.20 and out_p1[COCO_L_SHOULDER, 0] > 100.0,
    )

    # 37: Numeric webcam "--source 0" parsing + SPI Wi-Fi Stall ARG=2 preserves STM32 ACK flag
    st_cam0 = LowLatencyVideoStream("0", width=640, height=360)
    spi_st = JetsonSPIMaster(use_hardware=False)
    spi_st.send_ai_decision(cfg.spi.cmd_fall_confirmed, 1, has_active_fall=True)
    spi_st._virtual_stm32.simulate_user_ack_button()
    spi_st.send_ai_decision(cfg.spi.cmd_heartbeat, 2, has_active_fall=True)
    stall_ack_ok = True
    for _ in range(10):
        rec_s = spi_st.send_ai_decision(cfg.spi.cmd_heartbeat, 2, has_active_fall=True)
        if rec_s.mosi_frame[1] == cfg.spi.cmd_fall_confirmed or (rec_s.stm32_flags & MISO_FLAG_ACK_RECEIVED) == 0:
            stall_ack_ok = False
    assert_case(
        "37. Nhận diện Webcam '--source 0' sang int(0) & Nghẽn Wi-Fi RTSP (ARG=2) bảo toàn cờ ACK STM32",
        st_cam0._source == 0 and st_cam0.is_live and stall_ack_ok and spi_st.episode_acked,
    )

    # 38: Retrained CausalFallTCN HUD Probability Calibration (Thấp trên ngồi thẳng tĩnh, cao trên ngã nằm sàn)
    eng_cal = OnlineUnifiedFallEngine(clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.1)))
    sit_probs = []
    for step_i in range(60):
        t = step_i * dt
        p_sit = _pose(1, t, 8.0, 0.58, uy=155.0, h=140.0, cx=320.0, hy=215.0)
        _, pr_d = eng_cal.step_frame([p_sit], t, frame_size=(640, 360))
        sit_probs.append(pr_d.get(1, 0.0))
    eng_cal.reset()
    fall_probs = []
    for step_i in range(int(4.0 * 15)):
        t = step_i * dt
        if t < 0.8:
            pf = _pose(1, t, 4.0, 0.40, uy=90.0, h=200.0, cx=300.0, hy=160.0)
        elif t < 1.25:
            r = (t - 0.8) / 0.45
            pf = _pose(1, t, 4.0 + 82.0 * r, 0.40 + 1.45 * r, uy=90.0 + 170.0 * r, h=200.0 - 115.0 * r, cx=300.0, hy=160.0 + 100.0 * r)
        else:
            pf = _pose(1, t, 86.0, 1.85, uy=260.0, h=85.0, cx=300.0, hy=260.0)
        _, pr_d = eng_cal.step_frame([pf], t, frame_size=(640, 360))
        fall_probs.append(pr_d.get(1, 0.0))
    assert_case(
        "38. Hiệu chuẩn 1D-TCN trên HUD (Ngồi tĩnh p_med={:.2f} < 0.30 | Ngã nằm p_max={:.2f} > 0.55)".format(
            float(np.median(sit_probs)), float(max(fall_probs))
        ),
        float(np.median(sit_probs)) < 0.30 and float(max(fall_probs)) > 0.55,
    )

    # 39: Standing-height-normalized Propped-Arm Plank Guard blocks sustained plank while flat floor fall confirms
    cfg_t39 = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.1))
    # 39a: Sustained propped-arm plank (shoulders elevated 80px above floor, wrists directly under shoulders)
    kp_plank = np.zeros((COCO_NUM_KEYPOINTS, 3), dtype=np.float32)
    kp_plank[:, 2] = 0.90
    kp_plank[0, :2] = [375.0, 215.0]
    kp_plank[COCO_L_SHOULDER, :2] = [355.0, 225.0]
    kp_plank[COCO_R_SHOULDER, :2] = [355.0, 225.0]
    kp_plank[COCO_L_WRIST, :2] = [358.0, 298.0]   # dy_ref = 73/200 = 0.365 >= 0.22, dx_body = 3/210 = 0.014 <= 0.38
    kp_plank[COCO_R_WRIST, :2] = [352.0, 298.0]
    kp_plank[COCO_L_HIP, :2] = [255.0, 245.0]
    kp_plank[COCO_R_HIP, :2] = [255.0, 245.0]
    bb_plank = (180.0, 195.0, 390.0, 305.0)       # sh_lift = (305-225)/200 = 0.40 >= 0.28
    plank_geom_ok = is_plank_arm_propped(kp_plank, bb_plank, h_upright_ref=200.0, conf_min=0.28)

    # 39b: Flat unconscious fall with arm outstretched toward camera/side (should NOT trigger plank!)
    kp_flat = np.zeros((COCO_NUM_KEYPOINTS, 3), dtype=np.float32)
    kp_flat[:, 2] = 0.90
    kp_flat[0, :2] = [375.0, 285.0]
    kp_flat[COCO_L_SHOULDER, :2] = [355.0, 290.0]
    kp_flat[COCO_R_SHOULDER, :2] = [355.0, 290.0]
    kp_flat[COCO_L_WRIST, :2] = [445.0, 315.0]    # stretched sideways, sh_lift = 25/200 = 0.125 < 0.28
    kp_flat[COCO_R_WRIST, :2] = [360.0, 305.0]
    kp_flat[COCO_L_HIP, :2] = [255.0, 292.0]
    kp_flat[COCO_R_HIP, :2] = [255.0, 292.0]
    bb_flat = (180.0, 255.0, 445.0, 315.0)
    flat_geom_false = not is_plank_arm_propped(kp_flat, bb_flat, h_upright_ref=200.0, conf_min=0.28)

    fsm_39_plank = SpatiotemporalFallFSM(cfg_t39.kinematics, cfg_t39.spi)
    plank_fp = False
    for i in range(int(5.0 * 15)):
        t = i * dt
        if t < 0.8:
            p_now = _pose(1, t, 5.0, 0.42, uy=95.0, h=200.0, cx=285.0, hy=175.0)
        elif t < 1.8:
            r = (t - 0.8) / 1.0
            p_now = _pose(1, t, 5.0 + 70.0 * r, 0.42 + 1.40 * r, uy=95.0 + 120.0 * r, h=200.0 - 90.0 * r, cx=285.0, hy=175.0 + 70.0 * r)
        else:
            p_now = TrackedPerson(1, bb_plank, kp_plank.copy(), 0.92, t)
        if fsm_39_plank.step([p_now], t, frame_size=(640, 360)).cmd_byte == cfg_t39.spi.cmd_fall_confirmed:
            plank_fp = True

    fsm_39_flat = SpatiotemporalFallFSM(cfg_t39.kinematics, cfg_t39.spi)
    flat_tp = False
    for i in range(int(4.5 * 15)):
        t = i * dt
        if t < 0.8:
            p_now = _pose(1, t, 5.0, 0.42, uy=95.0, h=200.0, cx=285.0, hy=175.0)
        elif t < 1.2:
            r = (t - 0.8) / 0.4
            p_now = _pose(1, t, 5.0 + 84.0 * r, 0.42 + 2.50 * r, uy=95.0 + 190.0 * r, h=200.0 - 140.0 * r, cx=285.0, hy=175.0 + 115.0 * r)
        else:
            p_now = TrackedPerson(1, bb_flat, kp_flat.copy(), 0.92, t)
        if fsm_39_flat.step([p_now], t, frame_size=(640, 360)).cmd_byte == cfg_t39.spi.cmd_fall_confirmed:
            flat_tp = True

    assert_case(
        "39. Giải phẫu Chống tay Plank chuẩn hóa chiều cao đứng (chặn Plank 0% FP, bắt Ngã bẹp giang tay 100% TP)",
        plank_geom_ok and flat_geom_false and (not plank_fp) and flat_tp,
    )

    # 40: Dark-Room Aspect-Flip ID-Break Handover (fast collapse vs slow climb) + Orphaned Late-Switch Anchor Handover
    cfg_t40 = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.1))
    # 40a: Fast collapse ID-break (Track 1 upright -> 0.40s dark blur gap -> Track 2 horizontal flat floor)
    fsm_40a = SpatiotemporalFallFSM(cfg_t40.kinematics, cfg_t40.spi)
    handover_fast_tp = False
    for i in range(int(4.2 * 15)):
        t = i * dt
        if t < 0.8:
            pl = [_pose(1, t, 5.0, 0.42, uy=90.0, h=200.0, cx=300.0, hy=170.0)]
        elif t < 1.2:
            pl = []  # 0.40s motion-blur dropout in dark room
        else:
            pl = [_pose(2, t, 85.0, 2.05, uy=255.0, h=78.0, cx=310.0, hy=260.0)]
        if fsm_40a.step(pl, t, frame_size=(640, 360)).cmd_byte == cfg_t40.spi.cmd_fall_confirmed:
            handover_fast_tp = True

    # 40b: Slow descent ID-break (est_vy < 0.52 -> must NOT fabricate a fall!)
    fsm_40b = SpatiotemporalFallFSM(cfg_t40.kinematics, cfg_t40.spi)
    handover_slow_fp = False
    for i in range(int(4.8 * 15)):
        t = i * dt
        if t < 0.8:
            pl = [_pose(1, t, 5.0, 0.42, uy=150.0, h=200.0, cx=300.0, hy=220.0)]
        elif t < 1.85:
            pl = []  # 1.05s slow transition -> est_vy = 85 / (200 * 1.05) = 0.40 < 0.52
        else:
            pl = [_pose(2, t, 82.0, 1.85, uy=235.0, h=90.0, cx=310.0, hy=255.0)]
        if fsm_40b.step(pl, t, frame_size=(640, 360)).cmd_byte == cfg_t40.spi.cmd_fall_confirmed:
            handover_slow_fp = True

    # 40c: Orphaned Late-Switch Anchor Handover (Track 2 briefly appears alongside Track 1 at t=2.4s, then Track 1 vanishes!)
    fsm_40c = SpatiotemporalFallFSM(cfg_t40.kinematics, cfg_t40.spi)
    late_switch_tp = False
    for i in range(int(4.2 * 15)):
        t = i * dt
        if t < 0.7:
            pl = [_pose(1, t, 5.0, 0.42, uy=90.0, h=200.0, cx=300.0, hy=170.0)]
        elif t < 1.1:
            r = (t - 0.7) / 0.4
            pl = [_pose(1, t, 5.0 + 82.0 * r, 0.42 + 1.65 * r, uy=90.0 + 165.0 * r, h=200.0 - 120.0 * r, cx=300.0, hy=170.0 + 95.0 * r)]
        elif t < 2.6:
            pl = [_pose(1, t, 87.0, 2.07, uy=255.0, h=80.0, cx=300.0, hy=265.0)]
        elif t < 2.75:
            # ByteTrack briefly outputs BOTH old Track 1 and new Track 2 before dropping Track 1!
            pl = [
                _pose(1, t, 87.0, 2.07, uy=255.0, h=80.0, cx=300.0, hy=265.0),
                _pose(2, t, 87.0, 2.07, uy=255.0, h=80.0, cx=304.0, hy=265.0),
            ]
        else:
            pl = [_pose(2, t, 87.0, 2.07, uy=255.0, h=80.0, cx=304.0, hy=265.0)]
        if fsm_40c.step(pl, t, frame_size=(640, 360)).cmd_byte == cfg_t40.spi.cmd_fall_confirmed:
            late_switch_tp = True

    assert_case(
        "40. Bàn giao Đứt ID Phòng tối (nhanh=TP, chậm=0% FP) & Kế thừa Neo mồ côi khi Đổi ID muộn",
        handover_fast_tp and (not handover_slow_fp) and late_switch_tp,
    )

    # 41: Custom Room Evaluator (record_and_eval_custom_room.py) + Isolated Jetson Deployment Tarball Verification
    from scripts.record_and_eval_custom_room import evaluate_custom_folder

    custom_eval_ok = False
    tarball_ok = False
    tar_path = WS_ROOT / "dist" / "fall_ai_jetson_nano_r32_7_5.tar.gz"
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        # 41a: Test evaluate_custom_folder on 2 real 16:9 Blind Test Room 4 clips (1 fall + 1 adl)
        c_dir = tmp_root / "custom_2clips"
        c_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WS_ROOT / "data" / "raw_videos" / "gmdcsa24_16_9" / "gmd_s4_fall_03.mp4", c_dir / "fall_demo_01.mp4")
        shutil.copy2(WS_ROOT / "data" / "raw_videos" / "gmdcsa24_16_9" / "gmd_s4_adl_01.mp4", c_dir / "adl_demo_01.mp4")
        c_rep = evaluate_custom_folder(c_dir)
        custom_eval_ok = (
            c_rep["summary"]["TP"] == 1
            and c_rep["summary"]["TN"] == 1
            and c_rep["summary"]["FP"] == 0
            and (c_dir / "custom_eval_report.json").exists()
        )

        # 41b: Extract dist/fall_ai_jetson_nano_r32_7_5.tar.gz in isolation, check LF/AST/Zero-PC-deps & run E2E engine+SPI!
        if tar_path.exists():
            ext_dir = tmp_root / "jetson_isolated"
            ext_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(str(tar_path), "r:gz") as tf:
                tf.extractall(str(ext_dir))
            edge_root = ext_dir / "fall_ai_edge"
            sh_bytes = (edge_root / "scripts" / "jetson_setup_and_run.sh").read_bytes()
            lf_clean = (b"\r\n" not in sh_bytes) and (b"\r" not in sh_bytes)
            cfg_yaml_txt = (edge_root / "configs" / "fall_ai_config.yaml").read_text(encoding="utf-8")
            bed_empty = "bed_exclusion_polygons: []" in cfg_yaml_txt
            ast_clean = True
            forbidden = ("torch", "ultralytics", "pycuda", "matplotlib", "scipy", "sklearn")
            for py_f in sorted(edge_root.rglob("*.py")):
                code_t = py_f.read_text(encoding="utf-8")
                if "from __future__ import annotations" in code_t:
                    ast_clean = False
                tr_ast = ast.parse(code_t, filename=py_f.name)
                for nd in ast.walk(tr_ast):
                    if (hasattr(ast, "NamedExpr") and isinstance(nd, ast.NamedExpr)) or (
                        hasattr(ast, "Match") and isinstance(nd, ast.Match)
                    ):
                        ast_clean = False
                for nd in tr_ast.body:
                    if isinstance(nd, ast.Import) and any(a.name.split(".")[0] in forbidden for a in nd.names):
                        ast_clean = False
                    elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.split(".")[0] in forbidden:
                        ast_clean = False
            # Execute isolated subprocess from extracted tarball (stripped PYTHONPATH, assert module path is inside temp edge_root!)
            sub_code = (
                "import os, sys, numpy as np\n"
                "edge_root = os.getcwd()\n"
                "sys.path.insert(0, edge_root)\n"
                "import src.online_fall_engine as _ofe\n"
                "assert os.path.abspath(_ofe.__file__).startswith(os.path.abspath(edge_root)), _ofe.__file__\n"
                "from src.config_loader import load_fall_ai_config\n"
                "from src.online_fall_engine import OnlineUnifiedFallEngine\n"
                "from src.pose_tracker import TrackedPerson\n"
                "from src.spi_master_driver import JetsonSPIMaster\n"
                "from src.spi_packet import STM32_STATE_WAIT_30S\n"
                "cfg = load_fall_ai_config()\n"
                "eng = OnlineUnifiedFallEngine(cfg)\n"
                "spi = JetsonSPIMaster(use_hardware=False)\n"
                "fired = False; wait_ok = False\n"
                "for i in range(65):\n"
                "    t = i / 15.0\n"
                "    kp = np.zeros((17, 3), dtype=np.float32); kp[:, 2] = 0.92\n"
                "    if t < 0.8:\n"
                "        kp[0,:2]=[300,80]; kp[5,:2]=[290,110]; kp[6,:2]=[310,110]; kp[11,:2]=[292,190]; kp[12,:2]=[308,190]\n"
                "        bb=(260.0,65.0,340.0,275.0)\n"
                "    elif t < 1.2:\n"
                "        r=(t-0.8)/0.4; y=110+155*r\n"
                "        kp[0,:2]=[300+60*r,y-10]; kp[5,:2]=[300+45*r,y]; kp[6,:2]=[300+45*r,y]; kp[11,:2]=[280-20*r,190+78*r]; kp[12,:2]=[280-20*r,190+78*r]\n"
                "        bb=(220.0,y-20.0,390.0,295.0)\n"
                "    else:\n"
                "        kp[0,:2]=[365,258]; kp[5,:2]=[345,264]; kp[6,:2]=[345,264]; kp[11,:2]=[255,268]; kp[12,:2]=[255,268]\n"
                "        bb=(210.0,235.0,395.0,300.0)\n"
                "    dec, _ = eng.step_frame([TrackedPerson(1, bb, kp, 0.92, t)], t, frame_size=(640,360))\n"
                "    rec = spi.send_ai_decision(dec.cmd_byte, dec.arg_byte, has_active_fall=len(dec.active_fallen_ids)>0)\n"
                "    if dec.cmd_byte == cfg.spi.cmd_fall_confirmed: fired = True\n"
                "    if fired and rec.stm32_state == STM32_STATE_WAIT_30S: wait_ok = True\n"
                "assert fired and wait_ok and eng.tcn is not None, f'failed {fired} {wait_ok}'\n"
                "print('ISOLATED_TARBALL_OK')\n"
            )
            clean_env = dict(os.environ)
            clean_env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [sys.executable, "-c", sub_code],
                cwd=str(edge_root),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=30,
            )
            tarball_ok = lf_clean and bed_empty and ast_clean and (proc.returncode == 0) and ("ISOLATED_TARBALL_OK" in proc.stdout)

    assert_case(
        "41. Tự chấm phòng tự quay (custom_eval TP=1, TN=1) & Kiểm định Cô lập Gói Tarball Jetson Nano (LF + Py3.6 + 0 PyTorch)",
        custom_eval_ok and tarball_ok,
    )

    # 42: Final Deliverables, Verified JSON Metrics & Documentation Consistency Gate
    req_files = [
        WS_ROOT / "experiments" / "results" / "standard_room_benchmarks.json",
        WS_ROOT / "experiments" / "results" / "realworld_deployment_readiness.json",
        WS_ROOT / "experiments" / "results" / "tcn_retrain_calibration.json",
        WS_ROOT / "experiments" / "results" / "final_ai_benchmark_overview.png",
        WS_ROOT / "experiments" / "results" / "edge_latency_and_fps_benchmark.png",
        WS_ROOT / "reproduce_baseline" / "outputs" / "real_video_4way_comparison.png",
        WS_ROOT / "experiments" / "results" / "comprehensive_ai_evaluation_report.md",
        WS_ROOT / "dist" / "fall_ai_jetson_nano_r32_7_5.tar.gz",
    ]
    all_exist = all(p.exists() and p.stat().st_size > 200 for p in req_files)
    std_j = json.loads((WS_ROOT / "experiments" / "results" / "standard_room_benchmarks.json").read_text(encoding="utf-8"))
    rw_j = json.loads((WS_ROOT / "experiments" / "results" / "realworld_deployment_readiness.json").read_text(encoding="utf-8"))
    rep_md = (WS_ROOT / "experiments" / "results" / "comprehensive_ai_evaluation_report.md").read_text(encoding="utf-8")
    metrics_consistent = (
        std_j["urfd_blind_test_29_with_bed_roi"]["metrics"]["F1"] == 1.0
        and rw_j["2_val_unseen_room3_subject3_strict_live"]["no_bed_roi"]["metrics"]["FAR"] == 0.0
        and rw_j["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["metrics"]["FAR"] == 0.0
        and rw_j["4_continuous_multiepisode_spi_and_wifi_stall"]["passed"] is True
        and rw_j["5_real_pixel_2person_composite_onnx12"]["passed"] is True
        and rw_j["6_jetson_nano_4gb_budget_and_py36_audit"]["py36_compatible"] is True
        and ("319" in rep_md)
        and ("44/44" in rep_md)
    )
    assert_case(
        "42. Cổng nhất quán Sản phẩm Bàn giao Cuối cùng (JSON + Biểu đồ 300 DPI + Báo cáo + Tarball Jetson)",
        all_exist and metrics_consistent,
    )

    # 43: Frozen Dataset Manifest (219/219 Uniform ONNX-12, 0 SHA-256 Leakage, 0 Invalid Fall Intervals) & 10-Clip 04_SPEC Suite
    freeze_p = WS_ROOT / "data" / "splits" / "dataset_freeze_manifest.json"
    spec_rep_p = WS_ROOT / "data" / "raw_videos" / "spec_acceptance_16_9" / "custom_eval_report.json"
    freeze_ok = False
    spec_ok = False
    if freeze_p.exists():
        fj = json.loads(freeze_p.read_text(encoding="utf-8"))
        pub = fj.get("public_benchmark_summary", {})
        freeze_ok = (
            fj.get("all_checks_passed") is True
            and pub.get("total_videos") == 219
            and pub.get("uniform_onnx12_pose_caches") == 219
            and pub.get("zero_leakage_verified") is True
            and pub.get("invalid_fall_annotations") == 0
            and fj.get("gmdcsa24", {}).get("counts", {}).get("total_dark") == 43
            and fj.get("spec_acceptance_16_9", {}).get("train_val_hash_overlap") == 0
        )
    if spec_rep_p.exists():
        sj = json.loads(spec_rep_p.read_text(encoding="utf-8"))
        sm = sj.get("summary", {})
        spec_ok = (
            sm.get("total_clips") == 10
            and sm.get("F1") == 1.0
            and sm.get("FAR") == 0.0
            and sm.get("person_up_recovery_passed") == "2/2"
        )
    assert_case(
        "43. Đóng băng Dữ liệu (219/219 ONNX-12, 0 SHA-256 Leakage, 0 lỗi nhãn) & Bộ nghiệm thu 04_SPEC (10/10, PERSON_UP 2/2)",
        freeze_ok and spec_ok,
    )

    # 44: Safety Hold on Unconscious Victim Detector Dropout (>35s dark occlusion: 0 false PERSON_UP) + STM32 ACK_SEQ Sync + CAUCAFall Zero-Shot
    from src.spi_master_driver import _LinuxIoctlSpiDev

    fsm_dark_hold = SpatiotemporalFallFSM(clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.1), cfg.spi)
    dh_fell, dh_false_up, dh_real_up = False, False, False
    for step_i in range(int(42.0 * 15)):
        t = step_i * dt
        if t < 0.7:
            pl_dh = [_pose(1, t, 5.0, 0.40, uy=120.0, h=210.0, cx=260.0)]
        elif t < 1.1:
            r = (t - 0.7) / 0.4
            pl_dh = [_pose(1, t, 5.0 + 80.0 * r, 0.40 + 1.7 * r, uy=120.0 + 185.0 * r, h=210.0 - 115.0 * r, cx=260.0)]
        elif t < 4.0:
            pl_dh = [_pose(1, t, 85.0, 2.1, uy=305.0, h=95.0, cx=260.0)]
        elif t < 39.5:
            # Mất dấu hoàn toàn 35.5 giây trong bóng tối (> 30s WAIT_30S, không có người nào đứng dậy)
            pl_dh = []
        else:
            # Phút cuối nạn nhân thực sự bò ra và đứng thẳng dậy dưới ID mới = 19 đủ T_UP >= 1.0s
            pl_dh = [_pose(19, t, 5.0, 0.40, uy=125.0, h=208.0, cx=390.0)]
        dec_dh = fsm_dark_hold.step(pl_dh, t, frame_size=(640, 360))
        if dec_dh.cmd_byte == cfg.spi.cmd_fall_confirmed:
            dh_fell = True
        if dec_dh.cmd_byte == cfg.spi.cmd_person_up:
            if t < 39.5:
                dh_false_up = True
            else:
                dh_real_up = True

    spi_seq_sync = JetsonSPIMaster(use_hardware=False)
    head_ack5 = bytes([0x5A, 0x00, 0x01, 0x05])
    spi_seq_sync._virtual_stm32._next_miso = [0x5A, 0x00, 0x01, 0x05, crc8_0x07(head_ack5), 0xA5]
    _ = spi_seq_sync.send_ai_decision(0x01, 1, has_active_fall=False)
    rec_ev6 = spi_seq_sync.send_ai_decision(0x10, 1, has_active_fall=True)
    spi_seq_sync.close()

    cauca_p = WS_ROOT / "experiments" / "results" / "caucafall_zeroshot_benchmark.json"
    cauca_ok = False
    if cauca_p.exists():
        cj = json.loads(cauca_p.read_text(encoding="utf-8"))
        cm = cj.get("ours_strict_default_t_lie_2_1s", {}).get("metrics", {})
        cauca_ok = cm.get("N") == 100 and cm.get("FAR") == 0.0 and "G02_AwaisShah75_CONFIRMED_FALL" in cj.get("baselines_on_caucafall_100", {})

    assert_case(
        "44. Chống phát nhầm PERSON_UP khi mất dấu nạn nhân 35s + Đồng bộ ACK_SEQ STM32 (SEQ=5->6) + CAUCAFall Zero-Shot (N=100)",
        dh_fell
        and (not dh_false_up)
        and dh_real_up
        and hasattr(_LinuxIoctlSpiDev, "xfer2")
        and rec_ev6.mosi_frame[3] == 6
        and cauca_ok,
    )

    passed = sum(1 for _, ok in checks if ok)
    print("=== KET QUA KIEM THU PIPELINE AI: {}/{} PASS ===".format(passed, len(checks)))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(run_tests())
