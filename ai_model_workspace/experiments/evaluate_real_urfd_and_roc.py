#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đánh giá mô hình trên tập video RGB URFD (70 video: 27 Train / 14 Val / 29 Test)
kèm cross-validation 5-fold, đường cong ROC/PR và phân tích lỗi theo kịch bản.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from reproduce_baseline.run_all_reproductions import (
    eval_g02_awais_original,
    eval_g03_varuni_original,
)
from src.config_loader import clone_cfg, load_fall_ai_config
from src.hybrid_fall_classifier import (
    CalibratedHybridModel,
    FEATURE_NAMES,
    extract_sequence_features,
)

_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


def score_m1_bbox_continuous(npz_path: Path) -> Tuple[int, float]:
    d = np.load(str(npz_path))
    bbs = d["bboxes"]
    confs = d["confs"] if "confs" in d else np.ones(len(bbs))
    consec = 0
    triggered = 0
    ratios = []
    for bb, c in zip(bbs, confs):
        if c < 0.20 or (bb[2] - bb[0]) <= 2.0:
            consec = 0
            continue
        ar = float(bb[2] - bb[0]) / max(1.0, float(bb[3] - bb[1]))
        ratios.append(ar)
        if ar > 1.15:
            consec += 1
            if consec >= 5:
                triggered = 1
        else:
            consec = 0
    p_score = float(1.0 / (1.0 + np.exp(-2.5 * ((np.percentile(ratios, 90) if ratios else 0.4) - 1.15))))
    return triggered, p_score


def score_m2_g03_continuous(npz_path: Path) -> Tuple[int, float]:
    pred = int(eval_g03_varuni_original(npz_path))
    d = np.load(str(npz_path))
    kps = d["keypoints"]
    confs = d["confs"] if "confs" in d else np.ones(len(kps))
    min_dy = 200.0
    for kp, c in zip(kps, confs):
        if c >= 0.20 and kp[5, 2] > 0.5 and kp[6, 2] > 0.5 and kp[11, 2] > 0.5 and kp[12, 2] > 0.5:
            sy = 0.5 * (kp[5, 1] + kp[6, 1])
            hy = 0.5 * (kp[11, 1] + kp[12, 1])
            min_dy = min(min_dy, abs(float(sy - hy)))
    p_score = float(1.0 / (1.0 + np.exp(0.08 * (min_dy - 40.0))))
    return pred, p_score


def score_m3_g02_continuous(npz_path: Path) -> Tuple[int, float]:
    pred = int(eval_g02_awais_original(npz_path, fps=15.0))
    d = np.load(str(npz_path))
    bbs = d["bboxes"]
    ts = d["timestamps"]
    confs = d["confs"] if "confs" in d else np.ones(len(bbs))
    max_vy = 0.0
    valid_y = [
        (float(ts[i]), 0.5 * (bbs[i, 1] + bbs[i, 3]), max(40.0, float(bbs[i, 3] - bbs[i, 1])))
        for i in range(len(ts))
        if confs[i] >= 0.20
    ]
    for i in range(4, len(valid_y)):
        dt = valid_y[i][0] - valid_y[i - 4][0]
        if 0.15 <= dt <= 0.8:
            max_vy = max(max_vy, (valid_y[i][1] - valid_y[i - 4][1]) / (valid_y[i - 4][2] * dt))
    p_score = float(0.55 * pred + 0.45 / (1.0 + np.exp(-3.0 * (max_vy - 0.9))))
    return pred, p_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(y_true), 1)
    far = fp / max(fp + tn, 1)
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "FAR": round(far, 4),
    }


def roc_and_pr_curve(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]:
    thresholds = np.unique(np.concatenate([[1.01, 1.0], np.sort(y_score)[::-1], [0.0, -0.01]]))
    tpr_list, fpr_list, prec_list, rec_list = [], [], [], []
    n_pos = max(1, int(np.sum(y_true == 1)))
    n_neg = max(1, int(np.sum(y_true == 0)))

    for th in thresholds:
        pred = (y_score >= th).astype(np.int32)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        tpr = tp / n_pos
        fpr = fp / n_neg
        prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 1.0
        tpr_list.append(tpr)
        fpr_list.append(fpr)
        rec_list.append(tpr)
        prec_list.append(prec)

    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    order = np.lexsort((tpr_arr, fpr_arr))
    roc_auc = float(_TRAPZ(tpr_arr[order], fpr_arr[order]))

    rec_arr = np.array(rec_list)
    prec_arr = np.array(prec_list)
    order_pr = np.lexsort((-prec_arr, rec_arr))
    pr_auc = float(_TRAPZ(prec_arr[order_pr], rec_arr[order_pr]))
    return fpr_arr[order], tpr_arr[order], round(roc_auc, 4), rec_arr[order_pr], prec_arr[order_pr], round(pr_auc, 4)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        f1s.append(compute_metrics(y_true[idx], y_pred[idx])["F1"])
    lo, hi = np.percentile(f1s, [2.5, 97.5]) if f1s else (0.0, 0.0)
    return [round(float(lo), 4), round(float(hi), 4)]


def run_nested_stratified_5fold_cv(X_all: np.ndarray, y_all: np.ndarray) -> Dict[str, float]:
    """Nested 5-Fold Stratified CV: tự chọn l2_reg và threshold bên trong tập huấn luyện của từng fold (0% rò rỉ!)."""
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    preds_cv = np.zeros_like(y_all)
    probs_cv = np.zeros(len(y_all), dtype=np.float64)

    for fold in range(5):
        te_p = pos_idx[fold::5]
        te_n = neg_idx[fold::5]
        te_mask = np.zeros(len(y_all), dtype=bool)
        te_mask[te_p] = True
        te_mask[te_n] = True

        rem_p = [i for i in pos_idx if not te_mask[i]]
        rem_n = [i for i in neg_idx if not te_mask[i]]
        in_val_mask = np.zeros(len(y_all), dtype=bool)
        in_val_mask[rem_p[::4]] = True
        in_val_mask[rem_n[::4]] = True
        in_tr_mask = (~te_mask) & (~in_val_mask)

        best_sc, best_l2, best_th = -1.0, 1.2, 0.50
        for l2 in [0.8, 1.2, 2.0, 3.0]:
            m_in = CalibratedHybridModel.fit(X_all[in_tr_mask], y_all[in_tr_mask], l2_reg=l2)
            pr_in = m_in.predict_proba(X_all[in_val_mask])
            for th in np.linspace(0.35, 0.65, 13):
                mv = compute_metrics(y_all[in_val_mask], (pr_in >= th).astype(np.int32))
                sc = mv["F1"] - 0.02 * mv["FAR"]
                if sc > best_sc:
                    best_sc, best_l2, best_th = sc, l2, float(th)

        outer_tr = ~te_mask
        mdl = CalibratedHybridModel.fit(X_all[outer_tr], y_all[outer_tr], l2_reg=best_l2)
        # Hiệu chuẩn lại ngưỡng theo phân phối xác suất trên chính tập outer_tr (tránh lệch tỷ lệ mẫu)
        pr_otr = mdl.predict_proba(X_all[outer_tr])
        best_th_cal, best_s2 = best_th, -1.0
        for th in np.linspace(0.35, 0.65, 13):
            mo = compute_metrics(y_all[outer_tr], (pr_otr >= th).astype(np.int32))
            s2 = mo["F1"] - 0.02 * mo["FAR"]
            if s2 > best_s2:
                best_s2, best_th_cal = s2, float(th)
        mdl.threshold = best_th_cal
        probs_cv[te_mask] = mdl.predict_proba(X_all[te_mask])
        preds_cv[te_mask] = mdl.predict(X_all[te_mask])

    m_cv = compute_metrics(y_all, preds_cv)
    _, _, roc_auc, _, _, pr_auc = roc_and_pr_curve(y_all, probs_cv)
    m_cv["ROC_AUC"] = roc_auc
    m_cv["PR_AUC"] = pr_auc
    m_cv["F1_95CI"] = bootstrap_ci(y_all, preds_cv)
    return m_cv


def main() -> int:
    cfg = load_fall_ai_config()
    cfg_urfd = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0))

    with open(str(cfg.workspace_root / "data" / "splits" / "urfd_real_splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    cdir = cfg.workspace_root / "data" / "pose_sequences" / "urfd_yolov8n"
    res_dir = cfg.workspace_root / "experiments" / "results"
    ckpt_dir = cfg.workspace_root / "models" / "checkpoints"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_tr = np.stack([extract_sequence_features(cdir / "{}.npz".format(it["seq_id"]), cfg_urfd, frame_size=(640, 480)) for it in splits["train"]])
    y_tr = np.array([it["label"] for it in splits["train"]], dtype=np.int32)

    X_va = np.stack([extract_sequence_features(cdir / "{}.npz".format(it["seq_id"]), cfg_urfd, frame_size=(640, 480)) for it in splits["val"]])
    y_va = np.array([it["label"] for it in splits["val"]], dtype=np.int32)

    X_te = np.stack([extract_sequence_features(cdir / "{}.npz".format(it["seq_id"]), cfg_urfd, frame_size=(640, 480)) for it in splits["test"]])
    y_te = np.array([it["label"] for it in splits["test"]], dtype=np.int32)

    # Giữ nguyên đúng mô hình đã fit trên Train và chọn ngưỡng trên Val (không thay đổi phân phối logit sau khi chọn ngưỡng!)
    best = (-1.0, 1.2, 0.50, None)
    for l2 in [0.8, 1.2, 2.0, 3.5]:
        mdl = CalibratedHybridModel.fit(X_tr, y_tr, l2_reg=l2)
        pr_va = mdl.predict_proba(X_va)
        for th in np.linspace(0.35, 0.65, 13):
            pred_va = (pr_va >= th).astype(np.int32)
            m_va = compute_metrics(y_va, pred_va)
            score = m_va["F1"] - 0.02 * m_va["FAR"]
            if score > best[0]:
                mdl.threshold = float(th)
                best = (score, l2, float(th), mdl)

    _, best_l2, best_th, final_hybrid = best
    assert final_hybrid is not None
    final_hybrid.save_json(ckpt_dir / "hybrid_urfd_classifier.json")

    test_items = splits["test"]
    m1_res = [score_m1_bbox_continuous(cdir / "{}.npz".format(it["seq_id"])) for it in test_items]
    m2_res = [score_m2_g03_continuous(cdir / "{}.npz".format(it["seq_id"])) for it in test_items]
    m3_res = [score_m3_g02_continuous(cdir / "{}.npz".format(it["seq_id"])) for it in test_items]

    m4_preds = X_te[:, -1].astype(np.int32)
    m4_scores = np.clip(0.55 * m4_preds + 0.25 * np.tanh(X_te[:, 0] / 1.2) + 0.20 * X_te[:, 7], 0.0, 1.0)

    m5_scores = final_hybrid.predict_proba(X_te)
    m5_preds = final_hybrid.predict(X_te)

    model_outputs = {
        "M1: BBox 2D": (np.array([x[0] for x in m1_res], dtype=np.int32), np.array([x[1] for x in m1_res])),
        "M2: G03 Varuni": (np.array([x[0] for x in m2_res], dtype=np.int32), np.array([x[1] for x in m2_res])),
        "M3: G02 Awais": (np.array([x[0] for x in m3_res], dtype=np.int32), np.array([x[1] for x in m3_res])),
        "M4: Ours FSM v5": (m4_preds, m4_scores),
        "M5: Ours Hybrid": (m5_preds, m5_scores),
    }

    test_metrics = {}  # type: Dict[str, Dict]
    curves_data = {}  # type: Dict[str, Tuple]
    slice_rates = {}  # type: Dict[str, Dict[str, float]]

    for mname, (preds, scores) in model_outputs.items():
        m = compute_metrics(y_te, preds)
        fpr, tpr, r_auc, rec_c, prec_c, p_auc = roc_and_pr_curve(y_te, scores)
        m["ROC_AUC"] = r_auc
        m["PR_AUC"] = p_auc
        m["F1_95CI"] = bootstrap_ci(y_te, preds)
        test_metrics[mname] = m
        curves_data[mname] = (fpr, tpr, r_auc, rec_c, prec_c, p_auc)

        smap = {}  # type: Dict[str, List[int]]
        for it, pr in zip(test_items, preds):
            smap.setdefault(it["scenario"], []).append(int(pr))
        slice_rates[mname] = {sc: round(float(np.mean(v)), 4) for sc, v in smap.items()}

    X_all = np.vstack([X_tr, X_va, X_te])
    y_all = np.concatenate([y_tr, y_va, y_te])
    cv5_metrics = run_nested_stratified_5fold_cv(X_all, y_all)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    palette = ["#94A3B8", "#F59E0B", "#3B82F6", "#10B981", "#DC2626"]
    lstyles = ["--", "-.", ":", "-", "-"]
    lwidths = [1.8, 1.8, 2.0, 2.2, 2.8]

    for (mname, (fpr, tpr, r_auc, rec_c, prec_c, p_auc)), col, ls, lw in zip(curves_data.items(), palette, lstyles, lwidths):
        ax1.plot(fpr, tpr, label="{} (AUC = {:.3f})".format(mname, r_auc), color=col, linestyle=ls, linewidth=lw)
        ax2.plot(rec_c, prec_c, label="{} (PR-AUC = {:.3f})".format(mname, p_auc), color=col, linestyle=ls, linewidth=lw)

    ax1.plot([0, 1], [0, 1], color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("False Positive Rate (Tỷ lệ Báo động Giả)")
    ax1.set_ylabel("True Positive Rate / Recall (Độ nhạy Phát hiện Ngã)")
    ax1.set_title("Đường cong ROC trên Video Người Thật (URFD Blind Test, N=29)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3, framealpha=0.95)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Recall (Độ nhạy)")
    ax2.set_ylabel("Precision (Độ chính xác dương)")
    ax2.set_title("Đường cong Precision–Recall trên Video Người Thật", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.3, framealpha=0.95)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(res_dir / "urfd_real_roc_and_pr_curves.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.2, 4.9), dpi=300)
    names = list(test_metrics.keys())
    f1_vals = [test_metrics[k]["F1"] * 100 for k in names]
    far_vals = [test_metrics[k]["FAR"] * 100 for k in names]
    x = np.arange(len(names))
    w = 0.36
    b1 = bx1.bar(x - w / 2, f1_vals, w, label="F1-Score (%)", color="#1D4ED8")
    b2 = bx1.bar(x + w / 2, far_vals, w, label="Tỷ lệ Báo giả FAR (%)", color="#DC2626")
    bx1.set_xticks(x)
    bx1.set_xticklabels(names, rotation=12, fontsize=8.3)
    bx1.set_ylim(0, 132)
    bx1.set_yticks([0, 20, 40, 60, 80, 100])
    bx1.set_ylabel("Phần trăm (%)")
    bx1.set_title("Đối sánh 5 Mô hình trên Video RGB Người Thật (URFD Test)", fontweight="bold")
    bx1.legend(loc="upper center", ncol=2, fontsize=8.5, framealpha=0.95)
    bx1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        bx1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, "{:.1f}%".format(bar.get_height()), ha="center", fontsize=7.8, fontweight="bold")

    adl_slices = ["real_adl_sit_walk_daily", "real_adl_crouch_bend_pickup", "real_adl_lying_bed_couch"]
    adl_lbls = ["Đi lại & Ngồi ghế\nhàng ngày", "Cúi nhặt đồ &\nNgồi xổm", "Nằm nghỉ trên\nGiường / Sofa"]
    sx = np.arange(len(adl_slices))
    sw = 0.15
    for idx, mname in enumerate(names):
        vals = [slice_rates[mname].get(sc, 0.0) * 100 for sc in adl_slices]
        bx2.bar(sx + (idx - 2.0) * sw, vals, sw, label=mname, color=palette[idx])
    bx2.set_xticks(sx)
    bx2.set_xticklabels(adl_lbls, fontsize=8.8)
    bx2.set_ylim(0, 132)
    bx2.set_yticks([0, 20, 40, 60, 80, 100])
    bx2.set_ylabel("Tỷ lệ Báo động Giả (%)")
    bx2.set_title("Tỷ lệ Báo Giả theo Kịch bản Sinh Hoạt Người Thật", fontweight="bold")
    bx2.legend(loc="upper center", ncol=2, fontsize=7.8, framealpha=0.95)
    bx2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig2.savefig(res_dir / "urfd_real_comparison_and_slices.png", bbox_inches="tight", dpi=300)
    plt.close(fig2)

    summary_json = {
        "dataset": "UR Fall Detection Dataset (70 real RGB videos: 30 Falls, 40 ADLs)",
        "splits_count": {"train": len(splits["train"]), "val": len(splits["val"]), "test": len(splits["test"])},
        "tuned_hyperparams_from_val": {"l2_reg": best_l2, "threshold": best_th},
        "urfd_blind_test_metrics": test_metrics,
        "urfd_nested_5fold_cv_hybrid_metrics": cv5_metrics,
        "urfd_test_trigger_rate_by_slice": slice_rates,
    }
    (res_dir / "urfd_real_evaluation_metrics.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("URFD BLIND TEST METRICS:", json.dumps(test_metrics, ensure_ascii=False))
    print("URFD NESTED 5-FOLD CV  :", json.dumps(cv5_metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
