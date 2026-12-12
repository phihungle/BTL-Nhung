#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xuất model sang ONNX (IR=7, Opset=12, 384x640) cho TensorRT 8.2 trên Jetson Nano,
gộp BatchNorm cho 1D-TCN (.npz) và đo độ trễ suy luận (mean, p50, p95, FPS).
"""

import json
from pathlib import Path
import shutil
import sys
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import torch
from ultralytics import YOLO

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import load_fall_ai_config
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import PoseTrackerEngine, TrackedPerson
from src.spi_master_driver import JetsonSPIMaster
from src.temporal_seq_net import export_tcn_pt_to_npz


def export_jetson_opset12_onnx(pt_path: Path, force: bool = False) -> Path:
    onnx_target = pt_path.with_suffix(".onnx")
    need_export = force or (not onnx_target.exists()) or (onnx_target.stat().st_size < 1_000_000)
    if not need_export:
        om_chk = onnx.load(str(onnx_target))
        opsets = [o.version for o in om_chk.opset_import]
        if om_chk.ir_version > 7 or any(v > 12 for v in opsets):
            need_export = True

    if need_export:
        model = YOLO(str(pt_path))
        exported = Path(model.export(format="onnx", imgsz=[384, 640], opset=12, simplify=False))
        if exported.resolve() != onnx_target.resolve():
            shutil.move(str(exported), str(onnx_target))

    om = onnx.load(str(onnx_target))
    if om.ir_version > 7:
        om.ir_version = 7
        onnx.save(om, str(onnx_target))
    return onnx_target


def _bench_callable(fn, warmup: int = 8, runs: int = 60, sync_cuda: bool = False):
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-4), 2),
    }


def main() -> int:
    cfg = load_fall_ai_config()
    pt_path = Path(cfg.model.pose_weights)
    onnx_path = export_jetson_opset12_onnx(pt_path, force=False)

    tcn_pt = cfg.workspace_root / "models" / "checkpoints" / "causal_fall_tcn_gen3.pt"
    tcn_npz = Path(cfg.model.tcn_numpy_weights)
    if tcn_pt.exists():
        export_tcn_pt_to_npz(tcn_pt, tcn_npz)

    sample_img = cfg.workspace_root / "reproduce_baseline" / "outputs" / "sample_people_bus.jpg"
    img = cv2.imread(str(sample_img))
    img_16_9 = cv2.resize(img, (640, 360))

    model_pt = YOLO(str(pt_path))
    results = {}

    results["PyTorch CPU (FP32)"] = _bench_callable(
        lambda: model_pt.predict(img_16_9, imgsz=[384, 640], device="cpu", verbose=False),
        warmup=4,
        runs=30,
        sync_cuda=False,
    )

    edge_trk = PoseTrackerEngine(str(onnx_path), det_conf_thresh=0.25, prefer_edge_runtime=True)
    ts_bench = [0.0]

    def _run_edge_onnx():
        ts_bench[0] += 1.0 / 15.0
        edge_trk.infer_frame(img_16_9, ts_bench[0])

    results["ONNX Opset-12 Standalone (CPU)"] = _bench_callable(_run_edge_onnx, warmup=4, runs=35, sync_cuda=False)

    if torch.cuda.is_available():
        model_v8_gpu = YOLO(str(pt_path))
        results["GPU CUDA (YOLOv8n-Pose FT)"] = _bench_callable(
            lambda: model_v8_gpu.predict(img_16_9, imgsz=[384, 640], device="cuda:0", verbose=False),
            warmup=10,
            runs=80,
            sync_cuda=True,
        )

    # Đo độ trễ phần hậu xử lý (FSM + NumPy TCN + SPI)
    eng = OnlineUnifiedFallEngine(cfg)
    spi = JetsonSPIMaster(use_hardware=False)
    dummy_kp = np.ones((17, 3), dtype=np.float32) * 200.0
    dummy_kp[:, 2] = 0.90
    step_counter = [0]

    def _run_gen5_postproc():
        step_counter[0] += 1
        t_s = step_counter[0] * (1.0 / 15.0)
        p = TrackedPerson(1, (200.0, 120.0, 310.0, 340.0), dummy_kp, 0.92, t_s)
        dec, _ = eng.step_frame([p], t_s, frame_size=(640, 360))
        spi.send_ai_decision(dec.cmd_byte, dec.arg_byte, has_active_fall=len(dec.active_fallen_ids) > 0)

    post_stats = _bench_callable(_run_gen5_postproc, warmup=20, runs=400, sync_cuda=False)
    spi.close()

    om_meta = onnx.load(str(onnx_path))
    res_dir = cfg.workspace_root / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_resolution_ezviz_16_9": [640, 360],
        "exported_onnx_model": str(onnx_path.relative_to(cfg.workspace_root)),
        "onnx_ir_version": int(om_meta.ir_version),
        "onnx_opset_version": int(om_meta.opset_import[0].version),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "pure_numpy_tcn_weights": str(tcn_npz.relative_to(cfg.workspace_root)) if tcn_npz.exists() else "",
        "pure_numpy_tcn_size_kb": round(tcn_npz.stat().st_size / 1024.0, 2) if tcn_npz.exists() else 0.0,
        "jetson_nano_trtexec_cmd": "/usr/src/tensorrt/bin/trtexec --onnx=models/weights/yolov8n-pose-gen3-ft.onnx --saveEngine=models/weights/yolov8n-pose-gen3-ft.engine --fp16 --workspace=1024",
        "backbone_benchmarks": results,
        "gen5_unified_engine_and_spi_overhead": post_stats,
    }
    (res_dir / "edge_latency_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=300)
    bnames = list(results.keys())
    disp_names = [k.replace(" (", "\n(") for k in bnames]
    fps_vals = [results[k]["fps"] for k in bnames]
    p50_vals = [results[k]["p50_ms"] for k in bnames]
    p95_vals = [results[k]["p95_ms"] for k in bnames]

    cols = ["#64748B", "#0284C7", "#16A34A"][: len(bnames)]
    bars = ax1.bar(disp_names, fps_vals, color=cols, width=0.46)
    ax1.axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.8, label="Ngưỡng tối thiểu SPEC (15.0 FPS)")
    ax1.set_ylabel("Tốc độ xử lý (FPS)")
    ax1.set_ylim(0, max(fps_vals) * 1.25)
    ax1.set_title("Tốc độ Suy luận 16:9 (640×360 – Chuẩn Opset-12 IR-7 cho Jetson)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, "{:.1f} FPS".format(b.get_height()), ha="center", fontweight="bold", fontsize=9)

    x = np.arange(len(bnames))
    w = 0.34
    b_p50 = ax2.bar(x - w / 2, p50_vals, w, label="Độ trễ trung vị p50 (ms)", color="#0EA5E9")
    b_p95 = ax2.bar(x + w / 2, p95_vals, w, label="Độ trễ đuôi p95 (ms)", color="#F59E0B")
    ax2.axhline(66.67, color="#DC2626", linestyle="--", linewidth=1.6, label="Chu kỳ khung 15 Hz (66.7 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(disp_names)
    ax2.set_ylabel("Độ trễ suy luận (ms / frame)")
    ax2.set_ylim(0, max(max(p95_vals), 70.0) * 1.25)
    ax2.set_title("Độ trễ Toàn tuyến (Riêng FSM v5 + NumPy TCN + SPI chỉ {:.2f} ms!)".format(post_stats["mean_ms"]), fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b in list(b_p50) + list(b_p95):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, "{:.1f}".format(b.get_height()), ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(res_dir / "edge_latency_and_fps_benchmark.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Jetson Opset-12 ONNX + Pure-NumPy TCN exported & benchmarked:", json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
