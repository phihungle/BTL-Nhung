#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline chạy phát hiện té ngã trực tuyến cho Jetson Nano 4GB + STM32F103:
- Đọc luồng RTSP EZVIZ (GStreamer NVDEC), webcam (--source 0) hoặc file MP4 (15 FPS).
- Suy luận 17 khớp (TensorRT FP16 / ONNX Opset-12) + ByteTrack + Kalman.
- Quyết định bằng FSM + 1D-TCN (NumPy), gửi gói SPI 6-byte CRC-8 sang STM32 và hiển thị HUD (--show).
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.fall_fsm import FrameAIDecision, PostureState, resolve_bed_polygons_px
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import PoseTrackerEngine, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, CameraEgoMotionGuard, SkeletonKalmanPreprocessor
from src.spi_master_driver import JetsonSPIMaster
from src.spi_packet import MISO_FLAG_ACK_RECEIVED
from src.video_ingest import FramePacer, LowLatencyVideoStream, build_ezviz_rtsp_url

SKELETON_EDGES = [
    # Vùng đầu - mặt (0: Mũi, 1-2: Mắt trái/phải, 3-4: Tai trái/phải) nối xuống 2 vai (5-6)
    (0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    # Vùng vai & 2 cánh tay (5-6: Vai, 7-8: Khuỷu tay, 9-10: Cổ tay)
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    # Vùng thân & 2 chân (11-12: Hông, 13-14: Đầu gối, 15-16: Cổ chân)
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

STM32_STATE_NAMES = {
    0: "IDLE",
    1: "WAIT_30S",
    2: "ALARM_SMS",
    3: "WAIT_ACK",
    4: "RECOVERY",
    5: "EXHAUSTED",
}


def format_stm32_status(stm32_state: int, stm32_flags: int) -> str:
    """Định dạng ngắn gọn trạng thái vòng kín từ STM32F103 để hiển thị lên màn hình Demo."""
    if stm32_state < 0:
        return "N/A"
    name = STM32_STATE_NAMES.get(int(stm32_state), "S{}".format(stm32_state))
    if (int(stm32_flags) & MISO_FLAG_ACK_RECEIVED) != 0:
        return "{}[ACK]".format(name)
    return name


def save_bed_polygons_to_yaml(
    config_path: Path,
    polygons_norm: Sequence[Sequence[Tuple[float, float]]],
) -> None:
    """Cập nhật trường bed_exclusion_polygons trong fall_ai_config.yaml mà vẫn giữ nguyên chú thích YAML."""
    txt = config_path.read_text(encoding="utf-8")
    if polygons_norm:
        poly_lines = ["  bed_exclusion_polygons:        # Đa giác vùng giường ngủ chuẩn hóa [0..1] bất biến độ phân giải"]
        for poly in polygons_norm:
            pts_str = ", ".join("[{:.4f}, {:.4f}]".format(float(x), float(y)) for x, y in poly)
            poly_lines.append("    - [{}]".format(pts_str))
        replacement = "\n".join(poly_lines)
    else:
        replacement = "  bed_exclusion_polygons: []     # Đã tắt vùng loại trừ giường ngủ"

    pattern = re.compile(
        r"^  bed_exclusion_polygons:.*?(?=\n\S|\n\n|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    if pattern.search(txt):
        new_txt = pattern.sub(replacement, txt, count=1)
    else:
        new_txt = txt.rstrip() + "\n" + replacement + "\n"
    config_path.write_text(new_txt, encoding="utf-8")


def interactive_pick_bed_roi(
    frame_bgr: np.ndarray,
    config_path: Path,
) -> Optional[Tuple[Tuple[Tuple[float, float], ...], ...]]:
    """
    Mở cửa sổ click chuột chọn nhanh đa giác vùng giường/đệm (Bed Exclusion ROI) ngay tại phòng lắp đặt:
    - Click chuột trái: Thêm đỉnh (cần >= 3 điểm, thường 4 góc giường).
    - Phím 's' hoặc Enter: Lưu tọa độ chuẩn hóa [0..1] vào configs/fall_ai_config.yaml.
    - Phím 'c': Xóa các điểm vừa click để chấm lại.
    - Phím 'd': Xóa rỗng Bed ROI (tắt vùng loại trừ) và lưu.
    - Phím 'q' hoặc ESC: Hủy không thay đổi.
    """
    h_img, w_img = frame_bgr.shape[:2]
    pts_px = []  # type: List[Tuple[int, int]]
    win_name = "Chon Bed ROI (Click >=3 goc | s/Enter: Luu | c: Cham lai | d: Tat ROI | q: Huy)"

    def _on_mouse(event, x, y, flags, param):
        _ = (flags, param)
        if event == cv2.EVENT_LBUTTONDOWN:
            pts_px.append((int(np.clip(x, 0, w_img - 1)), int(np.clip(y, 0, h_img - 1))))

    win_flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(win_name, win_flags)
    cv2.resizeWindow(win_name, max(960, w_img * 2), max(540, h_img * 2))
    cv2.setMouseCallback(win_name, _on_mouse)

    result = None  # type: Optional[Tuple[Tuple[Tuple[float, float], ...], ...]]
    try:
        while True:
            vis = frame_bgr.copy()
            if len(pts_px) >= 2:
                arr = np.array(pts_px, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [arr], len(pts_px) >= 3, (0, 220, 255), 2)
            if len(pts_px) >= 3:
                overlay = vis.copy()
                cv2.fillPoly(overlay, [np.array(pts_px, dtype=np.int32)], (0, 200, 255))
                vis = cv2.addWeighted(overlay, 0.22, vis, 0.78, 0.0)
            for idx, (px, py) in enumerate(pts_px):
                cv2.circle(vis, (px, py), 5, (0, 60, 255), -1)
                cv2.putText(vis, str(idx + 1), (px + 6, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            cv2.rectangle(vis, (0, 0), (w_img, 30), (30, 45, 60), -1)
            cv2.putText(
                vis,
                "Pts:{} | LeftClick=Add | s/Enter=Save | c=Clear | d=Disable | q/ESC=Cancel".format(len(pts_px)),
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 255, 255),
                1,
            )
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(25) & 0xFF
            if key in (ord("q"), 27):
                result = None
                break
            elif key == ord("c"):
                pts_px.clear()
            elif key == ord("d"):
                save_bed_polygons_to_yaml(config_path, ())
                print("[OK] Đã tắt Bed ROI (bed_exclusion_polygons: []) trong {}".format(config_path))
                result = ()
                break
            elif key in (ord("s"), 13, 10) and len(pts_px) >= 3:
                poly_norm = tuple((round(px / float(w_img), 4), round(py / float(h_img), 4)) for px, py in pts_px)
                result = (poly_norm,)
                save_bed_polygons_to_yaml(config_path, result)
                print("[OK] Đã lưu Bed ROI chuẩn hóa {} vào {}".format(poly_norm, config_path))
                break
    finally:
        cv2.destroyWindow(win_name)
    return result


def draw_hud(
    frame: np.ndarray,
    tracked: List[TrackedPerson],
    decision: FrameAIDecision,
    bed_polys_raw,
    t_lie_target: float = 2.1,
    track_probs: Optional[Dict[int, float]] = None,
    is_ir_enhanced: bool = False,
    is_panning: bool = False,
    backend_tag: str = "",
    fps_live: float = 0.0,
    stm32_state: int = -1,
    stm32_flags: int = 0,
    show_key_hints: bool = False,
) -> np.ndarray:
    canvas = frame.copy()
    h_img, w_img = canvas.shape[:2]
    bed_polys_px = resolve_bed_polygons_px(bed_polys_raw, (w_img, h_img))

    for poly in bed_polys_px:
        pts_clipped = [[int(np.clip(pt[0], 2, w_img - 2)), int(np.clip(pt[1], 34, h_img - 2))] for pt in poly]
        pts = np.array(pts_clipped, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], True, (200, 180, 50), 2)
        cv2.putText(
            canvas,
            "BED ROI",
            (pts_clipped[0][0] + 6, min(h_img - 10, pts_clipped[0][1] + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 180, 50),
            1,
        )

    for p in tracked:
        pk = decision.persons.get(p.track_id)
        st = pk.state if pk else PostureState.STANDING_OR_SITTING
        bw_p = float(p.bbox_xyxy[2] - p.bbox_xyxy[0])
        bh_p = float(p.bbox_xyxy[3] - p.bbox_xyxy[1])
        n_kp35 = int(np.sum(p.keypoints_xyc[:, 2] >= 0.35))
        if p.track_id not in decision.active_fallen_ids:
            if n_kp35 < 4:
                continue
            if st == PostureState.STANDING_OR_SITTING and bw_p < 38.0 and bh_p < 85.0 and p.det_conf < 0.50:
                continue
        is_boot_verifying = (pk is not None and st == PostureState.STANDING_OR_SITTING and pk.lying_elapsed_sec >= 0.60)
        color = (
            (0, 180, 255)
            if is_boot_verifying
            else (
                (0, 210, 80)
                if st == PostureState.STANDING_OR_SITTING
                else ((0, 180, 255) if st in (PostureState.FALL_IMPACT, PostureState.LYING_VERIFY) else (0, 30, 255))
            )
        )
        x1, y1, x2, y2 = [int(v) for v in p.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        for i, j in SKELETON_EDGES:
            if p.keypoints_xyc[i, 2] >= 0.30 and p.keypoints_xyc[j, 2] >= 0.30:
                pt1 = (int(p.keypoints_xyc[i, 0]), int(p.keypoints_xyc[i, 1]))
                pt2 = (int(p.keypoints_xyc[j, 0]), int(p.keypoints_xyc[j, 1]))
                edge_col = (255, 190, 60) if (i < 5 or j < 5) else (255, 220, 0)
                cv2.line(canvas, pt1, pt2, edge_col, 2)
        n_vis_kp = 0
        for k_idx in range(min(17, int(p.keypoints_xyc.shape[0]))):
            if p.keypoints_xyc[k_idx, 2] >= 0.30:
                n_vis_kp += 1
                kx, ky = int(p.keypoints_xyc[k_idx, 0]), int(p.keypoints_xyc[k_idx, 1])
                kp_col = (0, 180, 255) if k_idx < 5 else ((0, 255, 255) if k_idx < 11 else (80, 255, 120))
                cv2.circle(canvas, (kx, ky), 4, (20, 20, 20), -1)
                cv2.circle(canvas, (kx, ky), 3, kp_col, -1)
        if pk is not None:
            p_str = " p={:.2f}".format(track_probs[p.track_id]) if (track_probs and p.track_id in track_probs) else ""
            lie_goal = (2.0 * t_lie_target) if is_boot_verifying else t_lie_target
            extra = " lie={:.1f}/{:.1f}s".format(pk.lying_elapsed_sec, lie_goal) if pk.lying_elapsed_sec > 0.0 else ""
            st_disp = "LYING_VERIFY" if is_boot_verifying else st.value
            lbl = "ID:{} {} | kp={}/17 ang={:.0f} vy={:.2f}{}{}".format(
                p.track_id, st_disp, n_vis_kp, pk.torso_angle, pk.vy, p_str, extra
            )
            cv2.putText(canvas, lbl, (x1, max(44, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 2)

    tags = []
    if backend_tag:
        tags.append(backend_tag.upper())
    if is_ir_enhanced:
        tags.append("IR")
    if is_panning:
        tags.append("PTZ")
    tag_txt = (" [" + "+".join(tags) + "]") if tags else ""
    fps_txt = "FPS={:4.1f} | ".format(fps_live) if fps_live > 0.0 else ""
    stm_txt = "STM32={} | ".format(format_stm32_status(stm32_state, stm32_flags)) if stm32_state >= 0 else ""

    banner_bg = (25, 25, 180) if decision.active_fallen_ids else ((140, 90, 20) if is_panning else (30, 45, 60))
    cv2.rectangle(canvas, (0, 0), (w_img, 32), banner_bg, -1)
    cv2.putText(
        canvas,
        "{}CMD={} | {}Fall={}{}".format(
            fps_txt, decision.cmd_name, stm_txt, decision.active_fallen_ids, tag_txt
        ),
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        2,
    )

    if show_key_hints:
        cv2.rectangle(canvas, (0, h_img - 22), (w_img, h_img), (20, 25, 35), -1)
        cv2.putText(
            canvas,
            "[q/ESC] Thoat   [r] Reset AI   [b] Chon nhanh Bed ROI",
            (8, h_img - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (210, 220, 230),
            1,
        )
    return canvas


def run_video_pipeline(
    source: str,
    out_video: Optional[str] = None,
    out_json: Optional[str] = None,
    use_hw_spi: bool = False,
    weights_override: Optional[str] = None,
    prefer_edge_runtime: bool = False,
    show_window: bool = False,
    t_lie_override: Optional[float] = None,
    enable_ptz_guard_override: Optional[bool] = None,
    pick_bed_roi_only: bool = False,
) -> int:
    cfg = load_fall_ai_config()
    if t_lie_override is not None:
        if not (2.0 <= float(t_lie_override) <= 5.0):
            raise ValueError("--t-lie={} nằm ngoài dải [2.0, 5.0] giây của FR-01 SPEC.".format(t_lie_override))
        cfg = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, t_lie_sec=float(t_lie_override)))

    use_ptz_guard = cfg.camera.enable_ptz_ego_guard if enable_ptz_guard_override is None else bool(enable_ptz_guard_override)
    config_yaml_path = cfg.workspace_root / "configs" / "fall_ai_config.yaml"

    stream = LowLatencyVideoStream(
        source,
        cfg.camera.frame_width,
        cfg.camera.frame_height,
        cfg.camera.ffmpeg_low_delay_opts,
        cfg.camera.preserve_aspect_ratio,
        prefer_jetson_nvdec=cfg.camera.prefer_jetson_gstreamer_nvdec,
        target_fps=cfg.camera.target_fps,
    )
    if not stream.start():
        raise RuntimeError("Không mở được nguồn video/RTSP: {}".format(source))

    if pick_bed_roi_only:
        try:
            ok_grab, sample_fr, _ = stream.read_timed()
            if not ok_grab or sample_fr is None:
                raise RuntimeError("Không đọc được khung hình đầu tiên từ nguồn: {}".format(source))
            interactive_pick_bed_roi(sample_fr, config_yaml_path)
            return 0
        finally:
            stream.stop()

    enhancer = AdaptiveNightIREnhancer() if cfg.camera.enable_night_ir_enhancer else None
    ego_guard = CameraEgoMotionGuard() if use_ptz_guard else None
    kalman_kp = SkeletonKalmanPreprocessor()
    w_path = weights_override if weights_override else cfg.model.pose_weights
    tracker = PoseTrackerEngine(
        w_path,
        cfg.model.tracker_config,
        cfg.model.det_conf_thresh,
        prefer_edge_runtime=prefer_edge_runtime,
    )
    engine = OnlineUnifiedFallEngine(cfg)
    spi_master = JetsonSPIMaster(use_hardware=use_hw_spi)

    pacer = FramePacer(cfg.camera.target_fps) if stream.is_live else None
    writer = None
    events = []
    frame_idx = 0
    demo_win = "Fall Detection Demo (Jetson Nano + STM32F103)"
    if show_window:
        win_flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
        cv2.namedWindow(demo_win, win_flags)
        cv2.resizeWindow(demo_win, 1280, 720)

    fps_ema = 0.0
    t_prev_wall = time.monotonic()

    try:
        while True:
            ok, raw_frame, t_sec = stream.read_timed()
            if not ok or raw_frame is None:
                if stream.is_live and stream.is_stalled:
                    has_fall_stalled = len(engine.fsm.active_fallen_ids) > 0
                    stall_arg = 2 if has_fall_stalled else 0
                    spi_master.send_ai_decision(
                        cfg.spi.cmd_heartbeat, stall_arg, has_active_fall=has_fall_stalled
                    )
                    if pacer is not None:
                        pacer.wait()
                    continue
                break

            if enhancer is not None:
                frame, ir_enh, bl_enh, _, _ = enhancer.process_periodic(raw_frame, period_frames=15)
                tracker.set_det_conf(enhancer.adaptive_det_conf(cfg.model.det_conf_thresh, ir_enh, bl_enh))
            else:
                frame, ir_enh = raw_frame, False

            h_f, w_f = frame.shape[:2]
            if writer is None and out_video:
                Path(out_video).parent.mkdir(parents=True, exist_ok=True)
                out_fps = cfg.camera.target_fps if stream.is_live else stream.source_fps
                writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w_f, h_f))

            tracked_raw = tracker.infer_frame(frame, t_sec)
            tracked = [
                TrackedPerson(
                    p.track_id,
                    p.bbox_xyxy,
                    kalman_kp.update(p.track_id, p.keypoints_xyc, timestamp_sec=p.timestamp_sec),
                    p.det_conf,
                    p.timestamp_sec,
                )
                for p in tracked_raw
            ]
            fg_boxes = [p.bbox_xyxy for p in tracked if p.det_conf >= 0.28]
            if ego_guard is not None:
                dx_bg, dy_bg, is_pan = ego_guard.update(frame, fg_boxes)
            else:
                dx_bg, dy_bg, is_pan = 0.0, 0.0, False

            decision, track_probs = engine.step_frame(
                tracked,
                t_sec,
                frame_size=(w_f, h_f),
                cam_shift_xy=(dx_bg, dy_bg),
                is_camera_panning=is_pan,
            )

            has_fall_now = len(decision.active_fallen_ids) > 0
            spi_rec = spi_master.send_ai_decision(decision.cmd_byte, decision.arg_byte, has_active_fall=has_fall_now)
            if decision.cmd_byte != cfg.spi.cmd_heartbeat:
                events.append(
                    {
                        "frame": frame_idx,
                        "time_sec": round(t_sec, 3),
                        "cmd": decision.cmd_name,
                        "spi_mosi_hex": [hex(x) for x in spi_rec.mosi_frame],
                        "stm32_state": spi_rec.stm32_state,
                        "stm32_flags": hex(spi_rec.stm32_flags),
                    }
                )

            now_wall = time.monotonic()
            dt_wall = max(1e-4, now_wall - t_prev_wall)
            t_prev_wall = now_wall
            inst_fps = 1.0 / dt_wall
            fps_ema = inst_fps if fps_ema <= 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            if writer is not None or show_window:
                hud_img = draw_hud(
                    frame,
                    tracked,
                    decision,
                    cfg.kinematics.bed_exclusion_polygons,
                    cfg.kinematics.t_lie_sec,
                    track_probs=track_probs,
                    is_ir_enhanced=ir_enh,
                    is_panning=is_pan,
                    backend_tag=tracker.backend_type,
                    fps_live=fps_ema,
                    stm32_state=spi_rec.stm32_state,
                    stm32_flags=spi_rec.stm32_flags,
                    show_key_hints=show_window,
                )
                if writer is not None:
                    writer.write(hud_img)
                if show_window:
                    cv2.imshow(demo_win, hud_img)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("r"):
                        engine.reset()
                        tracker.reset()
                        kalman_kp.reset()
                        print("[DEMO] Đã reset trạng thái AI FSM & Tracker.")
                    elif key == ord("b"):
                        new_polys = interactive_pick_bed_roi(frame, config_yaml_path)
                        if new_polys is not None:
                            cfg = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=new_polys))
                            engine.cfg = cfg
                            engine.fsm._cfg = cfg.kinematics
                            print("[DEMO] Đã cập nhật trực tiếp Bed ROI mới.")

            frame_idx += 1
            if pacer is not None:
                pacer.wait()
    finally:
        stream.stop()
        spi_master.close()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(str(out_json), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pipeline_generation": "Jetson Edge Pipeline (NVDEC + TRT/ONNX + FSM + NumPy 1D-TCN + SPI1)",
                    "pose_backend": tracker.backend_type,
                    "video_backend": stream.backend_name,
                    "camera_profile": cfg.camera.camera_model,
                    "t_lie_sec": cfg.kinematics.t_lie_sec,
                    "source": str(source),
                    "total_frames": frame_idx,
                    "events": events,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline AI Phát hiện Té ngã (Jetson Nano JetPack 4.6.5 + STM32F103)")
    ap.add_argument("--source", default=None, help="Đường dẫn file video hoặc URL RTSP")
    ap.add_argument("--ezviz-ip", default=None, help="Địa chỉ IP LAN của Camera EZVIZ C6N Pro 2K")
    ap.add_argument("--ezviz-code", default=None, help="Mã Verification Code 6 chữ in hoa dưới đáy Camera EZVIZ")
    ap.add_argument("--mainstream", action="store_true", help="Dùng luồng chính 2K (/101) thay vì luồng phụ mượt (/102)")
    ap.add_argument("--weights", default=None, help="Đường dẫn tùy chọn tới .engine / .onnx / .pt")
    ap.add_argument("--edge-runtime", action="store_true", help="Ép chạy đường biên TensorRT/ONNX + ByteTrack NumPy (0 cần Ultralytics)")
    ap.add_argument("--hw-spi", action="store_true", help="Mở cổng phần cứng /dev/spidev0.0 trên NVIDIA Jetson")
    ap.add_argument("--show", action="store_true", help="Hiển thị cửa sổ Demo trực tiếp (khung xương, FPS, trạng thái STM32)")
    ap.add_argument("--pick-bed-roi", action="store_true", help="Mở cửa sổ click chuột 4 góc chọn vùng giường ngủ (Bed ROI) và lưu vào YAML")
    ap.add_argument("--t-lie", type=float, default=None, help="Ghi đè nhanh thời gian nằm bất động T_LIE (2.0..5.0 giây)")
    ap.add_argument("--ptz-guard", action="store_true", help="Bật bộ lọc chống báo giả khi xoay camera PTZ (mặc định tắt cho camera cố định)")
    ap.add_argument("--out-video", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    src_arg = args.source
    if src_arg is None and args.ezviz_ip and args.ezviz_code:
        src_arg = build_ezviz_rtsp_url(args.ezviz_ip, args.ezviz_code, substream=not args.mainstream)
    if not src_arg:
        raise SystemExit("Cần truyền --source <path/rtsp> hoặc cặp --ezviz-ip <IP> --ezviz-code <CODE>")
    sys.exit(
        run_video_pipeline(
            src_arg,
            args.out_video,
            args.out_json,
            use_hw_spi=args.hw_spi,
            weights_override=args.weights,
            prefer_edge_runtime=args.edge_runtime,
            show_window=args.show,
            t_lie_override=args.t_lie,
            enable_ptz_guard_override=True if args.ptz_guard else None,
            pick_bed_roi_only=args.pick_bed_roi,
        )
    )
