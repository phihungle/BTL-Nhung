#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đóng gói các file runtime cần thiết sang dist/fall_ai_jetson_nano_r32_7_5.tar.gz để chép sang
Jetson Nano 4GB (Python 3.6.9, không kèm PyTorch/Ultralytics/pycuda, chuẩn dòng LF cho script).
"""

import ast
import io
from pathlib import Path
import sys
import tarfile
import time
from typing import List, Tuple

WS_ROOT = Path(__file__).resolve().parent.parent

RUNTIME_SRC_FILES = (
    "__init__.py",
    "config_loader.py",
    "video_ingest.py",
    "preprocessing.py",
    "pose_tracker.py",
    "features_17kp.py",
    "fall_fsm.py",
    "temporal_seq_net.py",
    "online_fall_engine.py",
    "spi_packet.py",
    "spi_master_driver.py",
    "pipeline_runner.py",
)

FORBIDDEN_TOPLEVEL_IMPORTS = ("torch", "ultralytics", "pycuda", "matplotlib", "scipy", "sklearn")

QUICKSTART_TEXT = """================================================================================
HƯỚNG DẪN TRIỂN KHAI NHANH MODEL AI PHÁT HIỆN TÉ NGÃ TRÊN NVIDIA JETSON NANO 4GB
(Bo mạch xác minh: t210ref | L4T R32.7.5 / JetPack 4.6.5 | Python 3.6.9 | TRT 8.2.1)
================================================================================

1. CHÉP & GIẢI NÉN 1 FILE DUY NHẤT SANG JETSON NANO (Qua cáp USB 192.168.55.1 hoặc LAN)
   Trên máy tính Windows (PowerShell tại thư mục ai_model_workspace):
     scp dist/fall_ai_jetson_nano_r32_7_5.tar.gz <user>@192.168.55.1:~/

   Trên Terminal Jetson Nano:
     cd ~
     tar -xzf fall_ai_jetson_nano_r32_7_5.tar.gz
     cd ~/fall_ai_edge

2. LƯU Ý NGUỒN ĐIỆN JETSON NANO (QUAN TRỌNG)
   - Chế độ MAXN 10W (khuyến nghị để chạy TensorRT FP16 mượt >= 15 FPS):
     BẮT BUỘC cấp nguồn giắc tròn DC 5V-4A và cắm Jumper J48.
   - Nếu đang cấp nguồn tạm bằng cáp Micro-USB (5W), KHÔNG chạy nvpmodel -m 0
     (chạy `sudo nvpmodel -m 1` trước để tránh sụt áp tắt nguồn đột ngột).

3. CẤU HÌNH CAMERA EZVIZ C6N PRO 2K TRƯỚC KHI CHẠY
   - Mở App EZVIZ -> Cài đặt Camera -> TẮT "Theo dõi chuyển động (Auto-Tracking)"
     để cố định góc camera và vùng giường (Bed ROI).
   - Lấy địa chỉ IP LAN (vd: 192.168.1.50) và Mã 6 chữ in hoa dưới đáy camera.

4. BIÊN DỊCH TENSORRT FP16 (CHỈ CHẠY LẦN ĐẦU ~2-4 PHÚT) & CHẠY TRỰC TIẾP
   (a) Chọn nhanh 4 góc mặt nệm giường (Bed ROI) bằng chuột ngay tại phòng đặt máy:
       bash scripts/jetson_setup_and_run.sh <IP_CAMERA_EZVIZ> <MA_6_CHU> --pick-bed-roi
       (Click 4 góc mặt nệm -> bấm 's' lưu vào configs/fall_ai_config.yaml)

   (b) Chạy Live hoàn chỉnh (GStreamer NVDEC + TensorRT FP16 + Pure-NumPy 1D-TCN + SPI1):
       bash scripts/jetson_setup_and_run.sh <IP_CAMERA_EZVIZ> <MA_6_CHU> --show
       (Phím nóng trên cửa sổ HUD: 'b' chọn lại Bed ROI | 'r' reset FSM | 'q' thoát)

   (c) Chạy dự phòng bằng Webcam USB cắm trực tiếp (khi phòng thi không có Wi-Fi RTSP):
       python3 -B src/pipeline_runner.py --source 0 --weights models/weights/yolov8n-pose-gen3-ft.engine --edge-runtime --hw-spi --show

   (d) Ghi nhanh video phòng thật (phím f=Ngã, u=Ngã+Đứng dậy, a=Sinh hoạt, q=Thoát) & tự kiểm chứng tại chỗ:
       python3 -B scripts/record_and_eval_custom_room.py --record --source 0 --out-dir custom_room_clips --clip-sec 15
       python3 -B scripts/record_and_eval_custom_room.py --eval-dir custom_room_clips

5. ĐẤU NỐI PHẦN CỨNG SPI1 (/dev/spidev0.0 @ 1 MHz, Mode 0, 3.3V) SANG STM32F103C8T6
   - Jetson J41 Pin 19 (SPI0_MOSI) -> STM32 PA7 (SPI1_MOSI)
   - Jetson J41 Pin 21 (SPI0_MISO) -> STM32 PA6 (SPI1_MISO)
   - Jetson J41 Pin 23 (SPI0_SCLK) -> STM32 PA5 (SPI1_SCK)
   - Jetson J41 Pin 24 (SPI0_CS0)  -> STM32 PA4 (SPI1_NSS)
   - Jetson J41 Pin 25 (GND)       -> STM32 GND
   Khung truyền: 6 byte [0xA5, CMD, ARG, 0x00, CRC8(0x07), 0x5A]
   CMD: 0x01=HEARTBEAT (ARG 0/1/2), 0x10=FALL_CONFIRMED, 0x11=PERSON_UP.
   MISO: [0x5A, STM32_STATE(0=IDLE,1=WAIT_30S,2=ALARM_SMS), FLAGS(b2=0x04 ACK), 0x00, CRC8, 0xA5].
"""


def _check_py36_and_zero_pc_deps(py_path: Path) -> List[str]:
    issues = []  # type: List[str]
    txt = py_path.read_text(encoding="utf-8")
    if "from __future__ import annotations" in txt:
        issues.append("{}: future annotations".format(py_path.name))
    tree = ast.parse(txt, filename=py_path.name)
    for node in ast.walk(tree):
        if hasattr(ast, "NamedExpr") and isinstance(node, ast.NamedExpr):
            issues.append("{}:L{} walrus".format(py_path.name, getattr(node, "lineno", 0)))
        if hasattr(ast, "Match") and isinstance(node, ast.Match):
            issues.append("{}:L{} match".format(py_path.name, getattr(node, "lineno", 0)))
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "dataclasses":
                    issues.append("{}: imports dataclasses".format(py_path.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "dataclasses":
                issues.append("{}: imports from dataclasses".format(py_path.name))

    # Top-level module body must never import PC-only heavy libraries
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_TOPLEVEL_IMPORTS:
                    issues.append("{}: top-level import {}".format(py_path.name, top))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in FORBIDDEN_TOPLEVEL_IMPORTS:
                issues.append("{}: top-level from-import {}".format(py_path.name, top))
    return issues


def _add_bytes_to_tar(
    tf: tarfile.TarFile,
    arcname: str,
    raw_bytes: bytes,
    mode: int = 0o644,
    mtime: float = 0.0,
) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(raw_bytes)
    info.mode = mode
    info.mtime = int(mtime or time.time())
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    tf.addfile(info, io.BytesIO(raw_bytes))


def build_bundle(out_tar_gz: Path) -> Path:
    entries = []  # type: List[Tuple[str, Path, bool, int]]
    # (arc_rel_path, src_path, normalize_lf, mode)
    entries.append(("configs/fall_ai_config.yaml", WS_ROOT / "configs" / "fall_ai_config.yaml", True, 0o644))
    for fn in RUNTIME_SRC_FILES:
        entries.append(("src/{}".format(fn), WS_ROOT / "src" / fn, True, 0o644))
    entries.append(("scripts/jetson_setup_and_run.sh", WS_ROOT / "scripts" / "jetson_setup_and_run.sh", True, 0o755))
    entries.append(("scripts/record_and_eval_custom_room.py", WS_ROOT / "scripts" / "record_and_eval_custom_room.py", True, 0o755))
    entries.append(("models/weights/yolov8n-pose-gen3-ft.onnx", WS_ROOT / "models" / "weights" / "yolov8n-pose-gen3-ft.onnx", False, 0o644))
    entries.append(("models/checkpoints/causal_fall_tcn_gen5.npz", WS_ROOT / "models" / "checkpoints" / "causal_fall_tcn_gen5.npz", False, 0o644))

    # Validate existence + Python 3.6.9 & zero-PC-deps + empty default Bed ROI
    cfg_txt = (WS_ROOT / "configs" / "fall_ai_config.yaml").read_text(encoding="utf-8")
    if "bed_exclusion_polygons: []" not in cfg_txt:
        raise RuntimeError("configs/fall_ai_config.yaml must keep default `bed_exclusion_polygons: []` for safe deployment!")

    all_issues = []  # type: List[str]
    for arc_rel, src_p, _, _ in entries:
        if not src_p.exists():
            raise FileNotFoundError("Missing required deploy file: {}".format(src_p))
        if src_p.suffix == ".py":
            all_issues.extend(_check_py36_and_zero_pc_deps(src_p))
    if all_issues:
        raise RuntimeError("Python 3.6.9 / Zero-PC-Dep check failed:\n  " + "\n  ".join(all_issues))

    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    with tarfile.open(str(out_tar_gz), "w:gz") as tf:
        for arc_rel, src_p, norm_lf, mode in entries:
            raw = src_p.read_bytes()
            if norm_lf:
                raw = raw.replace(b"\r\n", b"\n")
            _add_bytes_to_tar(tf, "fall_ai_edge/{}".format(arc_rel), raw, mode=mode, mtime=now_ts)
        qs_bytes = QUICKSTART_TEXT.replace("\r\n", "\n").encode("utf-8")
        _add_bytes_to_tar(tf, "fall_ai_edge/DEPLOY_QUICKSTART.txt", qs_bytes, mode=0o644, mtime=now_ts)

    return out_tar_gz


def main() -> int:
    out_p = WS_ROOT / "dist" / "fall_ai_jetson_nano_r32_7_5.tar.gz"
    res = build_bundle(out_p)
    size_mb = res.stat().st_size / (1024.0 * 1024.0)
    with tarfile.open(str(res), "r:gz") as tf:
        members = tf.getnames()
    print("=== JETSON NANO R32.7.5 DEPLOYMENT BUNDLE BUILT ===")
    print("Output : {} ({:.2f} MB, {} files)".format(res, size_mb, len(members)))
    for m in members:
        print("  -", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
