#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vẽ biểu đồ kết quả thực nghiệm (300 DPI) từ các file JSON trong experiments/results/:
1. experiments/results/final_ai_benchmark_overview.png
2. experiments/results/edge_latency_and_fps_benchmark.png
"""

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = WS_ROOT / "experiments" / "results"


def _load_json(name: str):
    p = RES_DIR / name
    if not p.exists():
        raise FileNotFoundError("Missing required verified JSON: {}".format(p))
    return json.loads(p.read_text(encoding="utf-8"))


def generate_benchmark_overview(std: dict, rw: dict, cauca: dict) -> Path:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.8), dpi=300)

    # --- Panel A: F1-Score (%) vs FAR (%) across 3 independent real-video datasets (No Bed ROI) ---
    ax = axes[0]
    n_r3 = sum(rw["2_val_unseen_room3_subject3_strict_live"]["no_bed_roi"]["metrics"][k] for k in ("TP", "TN", "FP", "FN"))
    n_r4 = sum(rw["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["metrics"][k] for k in ("TP", "TN", "FP", "FN"))
    n_4r = int(rw["2b_all_4_rooms_gmdcsa24_summary"]["all_4_rooms_combined_no_bed_roi"]["evaluated_clips_total"])
    c_m = cauca["ours_strict_default_t_lie_2_1s"]["metrics"]
    p_m = cauca["pooled_3dataset_blind_test_159"]["pooled_metrics"]

    labels_a = [
        "URFD Mù\n(N=29)\nChưa ROI",
        "GMDCSA\nPhòng 3\n(N={})".format(n_r3),
        "GMDCSA\nPhòng 4 Tối\n(N={})".format(n_r4),
        "GMDCSA\n4 Phòng\n(N={})".format(n_4r),
        "CAUCAFall\nZero-Shot\n(N={})".format(c_m["N"]),
        "Gộp 3 Tập\nTest Mù\n(N={})".format(p_m["N"]),
    ]
    f1_vals = [
        100.0 * std["urfd_blind_test_29_no_bed_roi"]["metrics"]["F1"],
        100.0 * rw["2_val_unseen_room3_subject3_strict_live"]["no_bed_roi"]["metrics"]["F1"],
        100.0 * rw["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["metrics"]["F1"],
        100.0 * rw["2b_all_4_rooms_gmdcsa24_summary"]["all_4_rooms_combined_no_bed_roi"]["metrics"]["F1"],
        100.0 * c_m["F1"],
        100.0 * p_m["F1"],
    ]
    far_vals = [
        100.0 * std["urfd_blind_test_29_no_bed_roi"]["metrics"]["FAR"],
        100.0 * rw["2_val_unseen_room3_subject3_strict_live"]["no_bed_roi"]["metrics"]["FAR"],
        100.0 * rw["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["metrics"]["FAR"],
        100.0 * rw["2b_all_4_rooms_gmdcsa24_summary"]["all_4_rooms_combined_no_bed_roi"]["metrics"]["FAR"],
        100.0 * c_m["FAR"],
        100.0 * p_m["FAR"],
    ]
    x = np.arange(len(labels_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1_vals, width=w, color="#1f77b4", label="F1-Score (%)", edgecolor="#102a43", linewidth=0.7)
    b2 = ax.bar(x + w / 2, far_vals, width=w, color="#d62728", label="Báo giả FAR (%)", edgecolor="#5c0b0b", linewidth=0.7)
    for bar, val in zip(b1, f1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.4, "{:.1f}%".format(val), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#102a43")
    for bar, val in zip(b2, far_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.4, "{:.1f}%".format(val), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#991b1b")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.5)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(A) Đánh Giá Trên 3 Bộ Dữ Liệu Thực (319 Video)\n(Chưa khoanh Bed ROI, Live ONNX-12, T_LIE=2.1s)", fontsize=9.6, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # --- Panel B: 81 Home-Room ADLs False-Alarm Slice Breakdown (No Bed ROI) ---
    ax = axes[1]
    slices = rw["2b_all_4_rooms_gmdcsa24_summary"]["all_4_rooms_combined_no_bed_roi"]["slices"]
    adl_order = [
        ("adl_daily_sit_walk", "Đi lại / Ngồi ghế /\nLaptop (N=34)"),
        ("adl_sleeping_bed", "Nằm ngủ trên giường\n(Chưa Bed ROI, N=12)"),
        ("adl_bend_pickup", "Cúi nhặt đồ / Buộc dây\n(N=11)"),
        ("adl_sitting_floor", "Ngồi bệt trên sàn\n(N=11)"),
        ("adl_bend_exercise", "Tập giãn cơ / Cúi sâu\n(N=7)"),
        ("adl_pushup", "Chống đẩy / Plank\n(N=4; Room 4 = 0/3)"),
        ("adl_sleeping_floor", "Nằm nghỉ sàn chậm\n(N=2)"),
    ]
    y_pos = np.arange(len(adl_order))
    tn_counts = []
    fp_counts = []
    y_labels = []
    for key, lbl in adl_order:
        tot = int(slices.get(key, {}).get("total", 0))
        trig = int(slices.get(key, {}).get("triggered", 0))
        tn_counts.append(tot - trig)
        fp_counts.append(trig)
        y_labels.append(lbl)

    ax.barh(y_pos, tn_counts, color="#2e7d32", alpha=0.88, label="Đúng (Không báo giả - TN)", edgecolor="#1b5e20", linewidth=0.7)
    ax.barh(y_pos, fp_counts, left=tn_counts, color="#e53935", alpha=0.92, label="Báo giả (FP)", edgecolor="#8e0000", linewidth=0.7)
    for idx, (tn_c, fp_c) in enumerate(zip(tn_counts, fp_counts)):
        tot = tn_c + fp_c
        ax.text(tot + 0.5, idx, "FP: {}/{}".format(fp_c, tot), va="center", ha="left", fontsize=8.0, fontweight="bold", color="#b71c1c" if fp_c > 0 else "#1b5e20")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tn_counts) + 8.5)
    ax.set_xlabel("Số clip sinh hoạt gia đình 16:9", fontsize=9.5, fontweight="bold")
    tot_adl_4r = sum(tn_counts) + sum(fp_counts)
    far_adl_4r = 100.0 * sum(fp_counts) / max(1, tot_adl_4r)
    ax.set_title(
        "(B) Kiểm toán Báo giả trên {} Clip Sinh Hoạt 4 Phòng\n(Chưa khoanh Bed ROI — Tổng TN = {}/{}, FAR = {:.2f}%)".format(
            tot_adl_4r, sum(tn_counts), tot_adl_4r, far_adl_4r
        ),
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # --- Panel C: HUD Probability Calibration (Pure-NumPy CausalFallTCN 37.6 KB) ---
    ax = axes[2]
    cal_sets = [
        ("URFD Test\n(N=29)", rw["3_urfd_blind_test_29_smart_bed_roi_and_hud_calibration"]["no_bed_roi"]["hud_prob_calibration"]),
        ("Phòng 3\nVal (N={})".format(n_r3), rw["2_val_unseen_room3_subject3_strict_live"]["no_bed_roi"]["hud_prob_calibration"]),
        ("Phòng 4 Tối\n(N={})".format(n_r4), rw["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["hud_prob_calibration"]),
        ("CAUCAFall\nZero-Shot\n(N=100)", cauca["ours_strict_default_t_lie_2_1s"]["hud_prob_calibration"]),
    ]
    xc = np.arange(len(cal_sets))
    wc = 0.25
    adl_med = [c[1]["ADL_frame_median"] for c in cal_sets]
    adl_p90 = [c[1]["ADL_frame_p90"] for c in cal_sets]
    fall_pk = [c[1]["Fall_clip_peak_median"] for c in cal_sets]

    r1 = ax.bar(xc - wc, adl_med, width=wc, color="#43a047", label="ADL Trung vị (Frame)", edgecolor="#1b5e20", linewidth=0.7)
    r2 = ax.bar(xc, adl_p90, width=wc, color="#fb8c00", label="ADL Phân vị 90% (P90)", edgecolor="#e65100", linewidth=0.7)
    r3 = ax.bar(xc + wc, fall_pk, width=wc, color="#c62828", label="Ca Ngã — Đỉnh Trung vị", edgecolor="#7f0000", linewidth=0.7)
    for bars, col in ((r1, "#1b5e20"), (r2, "#bf360c"), (r3, "#8e0000")):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "{:.3f}".format(v) if v < 0.1 else "{:.2f}".format(v), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.axhline(0.50, color="#37474f", linestyle=":", linewidth=1.1, label="Ngưỡng Val TCN (0.50)")
    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cal_sets], fontsize=8.4)
    ax.set_ylabel("Xác suất hiển thị p_tcn [0..1]", fontsize=9.5, fontweight="bold")
    ax.set_title("(C) Hiệu chuẩn Xác suất HUD (CausalFallTCN 37.6 KB)\n(Khoảng cách phân tách ADL ~0.01 vs Ngã ~0.98)", fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=7.4, frameon=True)

    plt.suptitle(
        "Tổng Quan Kết Quả Thực Nghiệm Khối Model AI Phát Hiện Té Ngã (Jetson Nano R32.7.5 + EZVIZ C6N Pro 2K)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_p = RES_DIR / "final_ai_benchmark_overview.png"
    fig.savefig(str(out_p), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_p


def generate_latency_chart(lat: dict, rw: dict) -> Path:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)

    # --- Panel A: Per-Frame Latency vs 66.7ms (15 FPS) Real-time Budget ---
    ax = axes[0]
    jet = rw["6_jetson_nano_4gb_budget_and_py36_audit"]
    post_mean = float(jet["postproc_mean_ms"])
    post_p95 = float(jet["postproc_p95_ms"])
    bb = lat["backbone_benchmarks"]
    gpu_mean = float(bb["GPU CUDA (YOLOv8n-Pose FT)"]["mean_ms"])
    onnx_cpu_mean = float(bb["ONNX Opset-12 Standalone (CPU)"]["mean_ms"])
    pt_cpu_mean = float(bb["PyTorch CPU (FP32)"]["mean_ms"])

    items = [
        ("Hậu xử lý AI + SPI\n(IR+Kalman+FSM+TCN)", post_mean, "#2e7d32"),
        ("GPU CUDA (RTX 4050)\nYOLOv8n-Pose FT", gpu_mean, "#1565c0"),
        ("Mục tiêu Jetson Nano\nTensorRT 8.2 FP16 (10W)", 28.0, "#0288d1"),
        ("ONNX Opset-12\nĐộc lập (CPU PC)", onnx_cpu_mean, "#fb8c00"),
        ("PyTorch FP32\n(CPU PC, Tham chiếu)", pt_cpu_mean, "#8e24aa"),
    ]
    y = np.arange(len(items))
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    bars = ax.barh(y, vals, color=cols, alpha=0.90, edgecolor="#263238", linewidth=0.7)
    ax.axvline(66.7, color="#c62828", linestyle="--", linewidth=1.6, label="Ngân sách 15 FPS (66.7 ms/khung)")
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        suffix = " ms (p95={:.2f} ms, {:.1f}% quỹ 15 FPS)".format(post_p95, 100.0 * v / 66.7) if idx == 0 else (
            " ms (~35 FPS, Ước tính FP16)" if idx == 2 else " ms ({:.1f} FPS)".format(1000.0 / max(v, 0.1))
        )
        ax.text(v + 1.2, idx, "{:.2f}{}".format(v, suffix) if v < 5 else "{:.1f}{}".format(v, suffix), va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1a237e" if idx != 0 else "#1b5e20")
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("Thời gian xử lý mỗi khung hình (ms — thấp hơn là tốt hơn)", fontsize=9.2, fontweight="bold")
    ax.set_title("(A) Ngân sách Độ trễ 15 FPS (EZVIZ 640×360)\n(Tầng FSM + NumPy TCN + SPI chỉ chiếm ~{:.1f}% quỹ!)".format(100.0 * post_mean / 66.7), fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # --- Panel B: Weight & Runtime Footprint on Jetson Nano 4GB ---
    ax = axes[1]
    onnx_mb = float(jet["onnx_exists_mb"])
    tcn_mb = float(jet["tcn_numpy_exists_kb"]) / 1024.0
    cats = [
        "YOLOv8n-Pose\nONNX IR=7 Opset=12",
        "CausalFallTCN\nPure-NumPy (.npz)",
        "Thư viện PyTorch /\nUltralytics (Runtime)",
        "Thư viện pycuda\n(Dùng ctypes libcudart)",
    ]
    mb_vals = [onnx_mb, tcn_mb, 0.0, 0.0]
    bar_cols = ["#1976d2", "#2e7d32", "#90a4ae", "#90a4ae"]
    xb = np.arange(len(cats))
    b_mb = ax.bar(xb, mb_vals, width=0.52, color=bar_cols, edgecolor="#263238", linewidth=0.7)
    annots = [
        "{:.2f} MB\n(384×640 16:9)".format(onnx_mb),
        "{:.2f} KB\n(0.04 MB)".format(float(jet["tcn_numpy_exists_kb"])),
        "0 MB\n(Loại bỏ 100%)",
        "0 MB\n(Loại bỏ 100%)",
    ]
    for bar, v, txt in zip(b_mb, mb_vals, annots):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#102a43")
    ax.set_ylim(0, 17.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylabel("Dung lượng trọng số / gói bắt buộc (MB)", fontsize=9.2, fontweight="bold")
    ax.set_title("(B) Dấu chân Triển khai trên Jetson Nano 4GB (L4T R32.7.5)\n(Tương thích 100% Python 3.6.9 — RAM trống sẵn ~2.8 GB)", fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.suptitle(
        "Kiểm Toán Hiệu Năng & Tài Nguyên Phần Cứng Biên (NVIDIA Jetson Nano 4GB + TensorRT 8.2.1)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_p = RES_DIR / "edge_latency_and_fps_benchmark.png"
    fig.savefig(str(out_p), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_p


def main() -> int:
    std = _load_json("standard_room_benchmarks.json")
    rw = _load_json("realworld_deployment_readiness.json")
    lat = _load_json("edge_latency_benchmark.json")
    cauca = _load_json("caucafall_zeroshot_benchmark.json")
    _ = _load_json("tcn_retrain_calibration.json")

    p1 = generate_benchmark_overview(std, rw, cauca)
    p2 = generate_latency_chart(lat, rw)
    print("Generated 300 DPI charts:")
    print("  -", p1, "({:.1f} KB)".format(p1.stat().st_size / 1024.0))
    print("  -", p2, "({:.1f} KB)".format(p2.stat().st_size / 1024.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
