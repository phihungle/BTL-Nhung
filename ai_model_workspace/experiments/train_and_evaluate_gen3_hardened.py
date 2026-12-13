#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Huấn luyện và so sánh pipeline cũ (Gen-2) với bản cải tiến (FSM + Pure-NumPy 1D-TCN)
trên tập URFD Blind Test (N=29) qua 6 điều kiện thử nghiệm (đủ sáng, đêm IR, blur, che khuất, PTZ, góc trần).
"""

import json
from pathlib import Path
import shutil
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from experiments.diagnose_realworld_stress import (
    deg_furniture_occlusion,
    deg_motion_blur,
    deg_night_ir_lowlight,
    deg_ptz_camera_tilt,
)
from src.config_loader import clone_cfg, load_fall_ai_config
from src.finetune_pose_domain import finetune_pose_backbone_for_ir_and_blur
from src.hybrid_fall_classifier import CalibratedHybridModel, combine_specialist_probs, extract_sequence_features
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import IoUTrackerFallback, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, CameraEgoMotionGuard, SkeletonKalmanPreprocessor
from src.temporal_seq_net import (
    CausalFallTCN,
    NUM_CHANNELS,
    OnlineCausalTCNPredictor,
    SEQ_WIN_FRAMES,
    export_tcn_pt_to_npz,
    generate_3d_multiview_pretrain_corpus,
    make_sliding_windows,
    sequence_to_causal_channels,
)


def augment_skeleton_traj_for_training(
    ts: np.ndarray,
    bbs: np.ndarray,
    kps: np.ndarray,
    confs: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ts_o, bbs_o, kps_o, cf_o = ts.copy(), bbs.copy(), kps.copy(), confs.copy()

    if mode == "mirror":
        valid = cf_o > 0.05
        bbs_o[valid, 0], bbs_o[valid, 2] = 640.0 - bbs[valid, 2], 640.0 - bbs[valid, 0]
        kp_m = kps_o[:, :, 2] > 0.05
        kps_o[:, :, 0] = np.where(kp_m, 640.0 - kps_o[:, :, 0], 0.0)
        for l_i, r_i in [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
            tmp = kps_o[:, l_i, :].copy()
            kps_o[:, l_i, :] = kps_o[:, r_i, :]
            kps_o[:, r_i, :] = tmp

    elif mode == "table_occ":
        y_occ = float(rng.uniform(300.0, 326.0))
        for i in range(len(ts_o)):
            if cf_o[i] <= 0.05:
                continue
            if bbs_o[i, 1] >= y_occ - 18.0:
                cf_o[i] = 0.0
                bbs_o[i] = 0.0
                kps_o[i] = 0.0
            else:
                bbs_o[i, 3] = min(bbs_o[i, 3], y_occ)
                for k_i in range(17):
                    if kps_o[i, k_i, 1] >= y_occ - 4.0:
                        kps_o[i, k_i, 2] = 0.02

    elif mode == "blur_jitter":
        noise = rng.normal(0.0, 4.0, size=kps_o[:, :, :2].shape).astype(np.float32)
        kp_m = kps_o[:, :, 2] > 0.1
        kps_o[:, :, :2] = np.where(kp_m[:, :, None], kps_o[:, :, :2] + noise, 0.0)
        bbs_o[:, :4] += rng.normal(0.0, 3.5, size=bbs_o.shape).astype(np.float32)
        cf_o[rng.random(len(cf_o)) < 0.10] = 0.05

    return ts_o, bbs_o, kps_o, cf_o


def _seq_to_training_window(seq_ch: np.ndarray, is_fall: bool) -> np.ndarray:
    wins = make_sliding_windows(seq_ch, SEQ_WIN_FRAMES)
    if not is_fall:
        return wins
    peak_scores = [float(np.max(w[0]) + 0.5 * np.mean(w[3, -15:])) for w in wins]
    best_i = int(np.argmax(peak_scores))
    sel = [wins[best_i]]
    if len(wins) > 1 and best_i != len(wins) - 1:
        sel.append(wins[-1])
    return np.stack(sel, axis=0)


def train_gen5_models(splits: Dict, c0_dir: Path, c1_dir: Path, cfg_eval) -> Tuple[OnlineCausalTCNPredictor, CalibratedHybridModel]:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Pre-train CausalFallTCN trên 2,200 quỹ đạo 3D Pinhole góc lắp phòng thực tế [12°..48°]
    X_pre, y_pre = generate_3d_multiview_pretrain_corpus(n_samples=2200, seed=42)
    mean_c = torch.from_numpy(np.mean(X_pre, axis=(0, 2), keepdims=True)).float()
    std_c = torch.from_numpy(np.where(np.std(X_pre, axis=(0, 2), keepdims=True) > 1e-5, np.std(X_pre, axis=(0, 2), keepdims=True), 1.0)).float()

    net = CausalFallTCN(in_ch=NUM_CHANNELS, hidden=32).to(device)
    opt_pre = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xp_t = ((torch.from_numpy(X_pre) - mean_c) / std_c).to(device)
    yp_t = torch.from_numpy(y_pre).to(device)

    net.train()
    for _ in range(18):
        perm = torch.randperm(len(Xp_t), device=device)
        for i in range(0, len(Xp_t), 64):
            idx = perm[i : i + 64]
            opt_pre.zero_grad()
            loss_fn(net(Xp_t[idx]), yp_t[idx]).backward()
            opt_pre.step()

    # 2. Tạo tập Fine-tune CHỈ từ tập Train (N=27, 0% rò rỉ Val/Test!)
    ft_wins, ft_lbls = [], []
    bio_X_tr, bio_y_tr = [], []
    tmp_aug_dir = WS_ROOT / "data" / "pose_sequences" / "_tmp_train_aug"
    tmp_aug_dir.mkdir(parents=True, exist_ok=True)

    for it in splits["train"]:
        sid = it["seq_id"]
        gt = bool(it["label"] == 1)
        d0 = np.load(str(c0_dir / "{}.npz".format(sid)))
        ts, bbs, kps, cfs = d0["timestamps"], d0["bboxes"], d0["keypoints"], d0["confs"]

        variants = [("orig", (ts, bbs, kps, cfs))]
        for aug_m in ("mirror", "table_occ", "blur_jitter"):
            variants.append((aug_m, augment_skeleton_traj_for_training(ts, bbs, kps, cfs, aug_m, rng)))

        for vtag, (t_v, b_v, k_v, c_v) in variants:
            ch = sequence_to_causal_channels(t_v, b_v, k_v, c_v)
            w_arr = _seq_to_training_window(ch, gt)
            ft_wins.append(w_arr)
            ft_lbls.append(np.full(len(w_arr), 1.0 if gt else 0.0, dtype=np.float32))

            # Chỉ đưa (orig, mirror) vào bộ chấm sinh cơ học tuyến tính để tránh post_dropout_ratio nhân tạo của table_occ làm lệch trọng số!
            if vtag in ("orig", "mirror"):
                p_tmp = tmp_aug_dir / "{}_{}.npz".format(sid, vtag)
                np.savez(str(p_tmp), timestamps=t_v, bboxes=b_v, keypoints=k_v, confs=c_v)
                bio_X_tr.append(extract_sequence_features(p_tmp, cfg_eval, frame_size=(640, 480)))
                bio_y_tr.append(1 if gt else 0)

        # CẮT BỎ NHIỄU MIỀN CAM1 90° (chỉ có nhãn dương 100%, không có ADL âm tính -> từng gây học vẹt báo giả trên hình co ngắn!)

    shutil.rmtree(str(tmp_aug_dir), ignore_errors=True)

    X_ft = np.concatenate(ft_wins, axis=0)
    y_ft = np.concatenate(ft_lbls, axis=0)
    X_mix = np.concatenate([X_ft, X_pre[:550]], axis=0)
    y_mix = np.concatenate([y_ft, y_pre[:550]], axis=0)

    mean_ft = torch.from_numpy(np.mean(X_mix, axis=(0, 2), keepdims=True)).float()
    std_ft = torch.from_numpy(np.where(np.std(X_mix, axis=(0, 2), keepdims=True) > 1e-5, np.std(X_mix, axis=(0, 2), keepdims=True), 1.0)).float()
    Xft_t = ((torch.from_numpy(X_mix) - mean_ft) / std_ft).to(device)
    yft_t = torch.from_numpy(y_mix).to(device)
    pos_w = torch.tensor([max(1.0, float(np.sum(y_mix == 0) / max(np.sum(y_mix == 1), 1)))], device=device)
    ft_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    opt_ft = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=3e-3)
    net.train()
    for _ in range(25):
        perm = torch.randperm(len(Xft_t), device=device)
        for i in range(0, len(Xft_t), 48):
            idx = perm[i : i + 48]
            opt_ft.zero_grad()
            ft_loss(net(Xft_t[idx]), yft_t[idx]).backward()
            opt_ft.step()
    net.eval()

    save_tcn_pt = WS_ROOT / "models" / "checkpoints" / "causal_fall_tcn_gen3.pt"
    save_tcn_npz = WS_ROOT / "models" / "checkpoints" / "causal_fall_tcn_gen5.npz"
    save_tcn_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.cpu().state_dict(), "mean": mean_ft.cpu(), "std": std_ft.cpu(), "threshold": 0.50}, str(save_tcn_pt))
    export_tcn_pt_to_npz(save_tcn_pt, save_tcn_npz)
    tcn_pred = OnlineCausalTCNPredictor(save_tcn_npz, threshold=0.50)

    bio_mdl = CalibratedHybridModel.fit(np.stack(bio_X_tr), np.array(bio_y_tr, dtype=np.int32), l2_reg=1.2)

    # 3. Hiệu chuẩn ngưỡng trên tập Val (N=14, 0% chạm Test!)
    val_scores, val_y = [], []
    tmp_val_dir = WS_ROOT / "data" / "pose_sequences" / "_tmp_val_cal"
    tmp_val_dir.mkdir(parents=True, exist_ok=True)
    for it in splits["val"]:
        sid = it["seq_id"]
        gt_v = int(it["label"])
        d_va = np.load(str(c0_dir / "{}.npz".format(sid)))
        ts_v, bb_v, kp_v, cf_v = d_va["timestamps"], d_va["bboxes"], d_va["keypoints"], d_va["confs"]
        v_cases = [("orig", (ts_v, bb_v, kp_v, cf_v))]
        for aug_m in ("mirror", "table_occ", "blur_jitter"):
            v_cases.append((aug_m, augment_skeleton_traj_for_training(ts_v, bb_v, kp_v, cf_v, aug_m, rng)))
        for vtag, (t_a, b_a, k_a, c_a) in v_cases:
            ch_va = sequence_to_causal_channels(t_a, b_a, k_a, c_a)
            p_tcn = tcn_pred.predict_sequence_max_prob(ch_va)
            p_vtmp = tmp_val_dir / "{}_{}.npz".format(sid, vtag)
            np.savez(str(p_vtmp), timestamps=t_a, bboxes=b_a, keypoints=k_a, confs=c_a)
            f_bio = extract_sequence_features(p_vtmp, cfg_eval, frame_size=(640, 480))
            p_bio = float(bio_mdl.predict_proba(f_bio)[0])
            val_scores.append(combine_specialist_probs(p_tcn, p_bio, f_bio))
            val_y.append(gt_v)
    shutil.rmtree(str(tmp_val_dir), ignore_errors=True)

    vs_arr, vy_arr = np.array(val_scores), np.array(val_y)
    best_th, best_sc = 0.54, -1.0
    for th in np.linspace(0.42, 0.68, 27):
        pr = (vs_arr >= th).astype(np.int32)
        tp = int(np.sum((vy_arr == 1) & (pr == 1)))
        fp = int(np.sum((vy_arr == 0) & (pr == 1)))
        fn = int(np.sum((vy_arr == 1) & (pr == 0)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        sc = f1 - 0.02 * fp
        if sc > best_sc:
            best_sc = sc
            best_th = float(th)

    bio_mdl.threshold = best_th
    bio_mdl.save_json(WS_ROOT / "models" / "checkpoints" / "hybrid_gen3_multidomain.json")
    torch.save({"state_dict": net.cpu().state_dict(), "mean": mean_ft.cpu(), "std": std_ft.cpu(), "threshold": best_th}, str(save_tcn_pt))
    export_tcn_pt_to_npz(save_tcn_pt, save_tcn_npz)
    tcn_pred.threshold = best_th
    return tcn_pred, bio_mdl


def eval_gen5_on_condition(
    items: List[Dict],
    model_yolo_ft: YOLO,
    tcn_pred: OnlineCausalTCNPredictor,
    bio_mdl: CalibratedHybridModel,
    cfg_eval,
    cfg_live_25s,
    degrade_fn: Optional[Callable],
    cache_dir: Path,
    video_key: str = "video_rel",
) -> Dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    scene_mon = AdaptiveNightIREnhancer()
    rng = np.random.default_rng(42)

    y_true, preds_clip, preds_strict_live, det_rates = [], [], [], []

    for it in items:
        sid = it["seq_id"]
        npz_p = cache_dir / "{}_gen5_raw.npz".format(sid) if degrade_fn is deg_ptz_camera_tilt else (cache_dir / "{}_gen3ft.npz".format(sid))
        if not npz_p.exists():
            cap = cv2.VideoCapture(str(WS_ROOT / "data" / it[video_key]))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            stride = 2 if src_fps >= 24.0 else 1
            raw_frames, ts_l = [], []
            raw_i, step_i = 0, 0
            is_dark_clip, is_blur_clip = False, False
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if raw_i % stride == 0:
                    if degrade_fn is not None:
                        fr = degrade_fn(fr, step_i, rng)
                    step_i += 1
                    fr_clean, ir_flag, bl_flag, _, _ = scene_mon.process(fr)
                    is_dark_clip = is_dark_clip or ir_flag
                    is_blur_clip = is_blur_clip or bl_flag
                    raw_frames.append(fr_clean)
                    ts_l.append(raw_i / src_fps)
                raw_i += 1
            cap.release()

            adapt_conf = scene_mon.adaptive_det_conf(0.22, is_dark_clip, is_blur_clip)
            yolo_out = model_yolo_ft.predict(raw_frames, batch=32, conf=min(0.12, adapt_conf), verbose=False, device=device)
            tracker = IoUTrackerFallback()
            ego_guard = CameraEgoMotionGuard()
            kalman_kp = SkeletonKalmanPreprocessor()

            bb_raw_l, kp_raw_l, cf_l, tid_l, pan_l, shift_l = [], [], [], [], [], []

            for fr_img, r0, t_s in zip(raw_frames, yolo_out, ts_l):
                fg_boxes = []
                best_p = None
                if r0.boxes is not None and r0.keypoints is not None and len(r0.boxes) > 0:
                    boxes = r0.boxes.xyxy.cpu().numpy()
                    confs = r0.boxes.conf.cpu().numpy()
                    kps = r0.keypoints.data.cpu().numpy()
                    raw_d = [
                        ((float(boxes[j][0]), float(boxes[j][1]), float(boxes[j][2]), float(boxes[j][3])), kps[j], float(confs[j]))
                        for j in range(len(boxes)) if kps[j].shape == (17, 3)
                    ]
                    fg_boxes = [d[0] for d in raw_d if d[2] >= 0.24]
                    tracked = tracker.update(raw_d, t_s, high_conf_thresh=adapt_conf)
                    if tracked:
                        best_p = max(tracked, key=lambda p: (p.bbox_xyxy[2] - p.bbox_xyxy[0]) * (p.bbox_xyxy[3] - p.bbox_xyxy[1]) * p.det_conf)

                dx_bg, dy_bg, is_pan = ego_guard.update(fr_img, fg_boxes)
                pan_l.append(is_pan)
                shift_l.append([dx_bg, dy_bg])

                if best_p is not None:
                    sm_kp = kalman_kp.update(best_p.track_id, best_p.keypoints_xyc.astype(np.float32))
                    bx = np.array(best_p.bbox_xyxy, dtype=np.float32)
                    bb_raw_l.append(bx)
                    kp_raw_l.append(sm_kp.astype(np.float32))
                    cf_l.append(float(best_p.det_conf))
                    tid_l.append(int(best_p.track_id))
                else:
                    bb_raw_l.append(np.zeros(4, dtype=np.float32))
                    kp_raw_l.append(np.zeros((17, 3), dtype=np.float32))
                    cf_l.append(0.0)
                    tid_l.append(-1)

            np.savez_compressed(
                str(npz_p),
                timestamps=np.array(ts_l, dtype=np.float32),
                bboxes=np.stack(bb_raw_l, axis=0),
                keypoints=np.stack(kp_raw_l, axis=0),
                confs=np.array(cf_l, dtype=np.float32),
                track_ids=np.array(tid_l, dtype=np.int32),
                cam_panning=np.array(pan_l, dtype=bool),
                cam_shifts=np.array(shift_l, dtype=np.float32),
            )

        d = np.load(str(npz_p))
        pans = d["cam_panning"] if "cam_panning" in d else np.zeros(len(d["timestamps"]), dtype=bool)
        shifts = d["cam_shifts"] if "cam_shifts" in d else np.zeros((len(d["timestamps"]), 2), dtype=np.float32)
        det_rates.append(float(np.mean(d["confs"] >= 0.22)))

        # Mode A: Short-Clip Benchmark (phù hợp clip URFD bị cắt ngắn < 1.8s hậu va chạm)
        ch_seq = sequence_to_causal_channels(d["timestamps"], d["bboxes"], d["keypoints"], d["confs"], cam_shifts=shifts, cam_panning=pans)
        p_tcn = tcn_pred.predict_sequence_max_prob(ch_seq)
        f_bio = extract_sequence_features(npz_p, cfg_eval, frame_size=(640, 480))
        p_bio = float(bio_mdl.predict_proba(f_bio)[0])
        p_ens = combine_specialist_probs(p_tcn, p_bio, f_bio)
        preds_clip.append(int(p_ens >= bio_mdl.threshold))

        # Mode B: Strict Live Streaming OnlineUnifiedFallEngine (T_LIE = 2.5s, 0% EOF-Hold) — kiểm định tỷ lệ báo giả FAR trên ADL dài!
        live_eng = OnlineUnifiedFallEngine(cfg_live_25s)
        fired_live = False
        tids = d["track_ids"] if "track_ids" in d else np.ones(len(d["timestamps"]), dtype=np.int32)
        for k in range(len(d["timestamps"])):
            tk = float(d["timestamps"][k])
            is_pk = bool(pans[k])
            dx_k, dy_k = float(shifts[k, 0]), float(shifts[k, 1])
            if d["confs"][k] >= 0.16 and (d["bboxes"][k, 2] - d["bboxes"][k, 0]) > 2.0:
                pl = [TrackedPerson(max(1, int(tids[k])), tuple(float(v) for v in d["bboxes"][k]), d["keypoints"][k], float(d["confs"][k]), tk)]
            else:
                pl = []
            dec_l, _ = live_eng.step_frame(pl, tk, frame_size=(640, 480), cam_shift_xy=(dx_k, dy_k), is_camera_panning=is_pk)
            if dec_l.cmd_byte == cfg_live_25s.spi.cmd_fall_confirmed:
                fired_live = True
        preds_strict_live.append(int(fired_live))
        y_true.append(int(it["label"]))

    yt = np.array(y_true)

    def _calc(pg_arr):
        pg = np.asarray(pg_arr, dtype=np.int32)
        tp = int(np.sum((yt == 1) & (pg == 1)))
        tn = int(np.sum((yt == 0) & (pg == 0)))
        fp = int(np.sum((yt == 0) & (pg == 1)))
        fn = int(np.sum((yt == 1) & (pg == 0)))
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-6) if (pr + rc) > 0 else 0.0
        far = fp / max(fp + tn, 1) if (fp + tn) > 0 else 0.0
        return {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Precision": round(pr, 4), "Recall": round(rc, 4),
            "F1": round(f1, 4), "FAR": round(far, 4),
        }

    m_clip = _calc(preds_clip)
    m_live = _calc(preds_strict_live)
    return {
        "avg_pose_det_rate": round(float(np.mean(det_rates)), 4),
        "Gen3_Online_Hardened": m_clip,
        "Strict_Live_ADL_FAR_T_LIE_2_5s": {
            "ADL_FP": m_live["FP"],
            "ADL_TN": m_live["TN"],
            "Live_ADL_FAR": m_live["FAR"],
            "note": "URFD fall clips end 0.8..1.7s post-impact (< 2.5s T_LIE); GMDCSA-24 tests full >=3.0s live recall.",
        },
    }


def main() -> int:
    cfg = load_fall_ai_config()
    cfg_eval = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0))
    cfg_live_25s = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=cfg.kinematics.t_lie_sec))
    with open(str(WS_ROOT / "data" / "splits" / "urfd_real_splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    pose_root = WS_ROOT / "data" / "pose_sequences"
    res_dir = WS_ROOT / "experiments" / "results"

    ft_pt = finetune_pose_backbone_for_ir_and_blur(force=False)
    model_yolo_ft = YOLO(str(ft_pt))

    t0 = time.perf_counter()
    tcn_pred, bio_mdl = train_gen5_models(splits, pose_root / "urfd_yolov8n", pose_root / "urfd_cam1_yolov8n", cfg_eval)
    print("Trained Ensemble (Pure-NumPy TCN + Biomech) in {:.1f}s (th={:.3f})".format(time.perf_counter() - t0, bio_mdl.threshold))
    print("Active Biomech Weights:", [round(float(x), 3) for x in bio_mdl.weights])

    test_items = splits["test"]
    cam1_test = [
        {"seq_id": it["seq_id"], "video_rel": "raw_videos/urfd_cam1_rgb/{}_cam1_rgb.mp4".format(it["seq_id"]), "label": 1}
        for it in test_items if it["label"] == 1
    ]

    gen2_diag = json.loads((res_dir / "gen2_realworld_stress_diagnosis.json").read_text(encoding="utf-8"))
    gen3_diag = {}
    conds = [
        ("1_clean_room_cam0", test_items, None, "urfd_gen3ft_clean", "video_rel"),
        ("2_night_ir_lowlight", test_items, deg_night_ir_lowlight, "urfd_gen3ft_night_ir", "video_rel"),
        ("3_fast_motion_blur", test_items, deg_motion_blur, "urfd_gen3ft_blur", "video_rel"),
        ("4_furniture_occlusion", test_items, deg_furniture_occlusion, "urfd_gen3ft_occ", "video_rel"),
        ("5_ptz_camera_tilt", test_items, deg_ptz_camera_tilt, "urfd_gen3ft_ptz", "video_rel"),
        ("6_ceiling_overhead_cam1", cam1_test, None, "urfd_gen3ft_cam1", "video_rel"),
    ]

    for key, items_c, fn_c, sub_d, vkey in conds:
        gen3_diag[key] = eval_gen5_on_condition(
            items_c, model_yolo_ft, tcn_pred, bio_mdl, cfg_eval, cfg_live_25s, fn_c, pose_root / sub_d, vkey
        )
        g2_on = gen2_diag[key]["Gen2_Online_FSM_only"]
        g2_off = gen2_diag[key]["Gen2_Offline_Hybrid"]
        g3_on = gen3_diag[key]["Gen3_Online_Hardened"]
        live_far = gen3_diag[key]["Strict_Live_ADL_FAR_T_LIE_2_5s"]["Live_ADL_FAR"]
        print(
            "{:25s} | Det: {:.2f}->{:.2f} | Gen2-On F1={:.3f} | Gen2-Off F1={:.3f} (FAR={:4.1f}%) "
            "==> Gen5 F1={:.3f} (ClipFAR={:4.1f}% | StrictLiveFAR={:4.1f}%)".format(
                key,
                gen2_diag[key]["avg_pose_det_rate"],
                gen3_diag[key]["avg_pose_det_rate"],
                g2_on["F1"],
                g2_off["F1"],
                g2_off["FAR"] * 100,
                g3_on["F1"],
                g3_on["FAR"] * 100,
                live_far * 100,
            )
        )

    combined = {"gen2": gen2_diag, "gen3": gen3_diag}
    (res_dir / "gen2_vs_gen3_realworld_stress_results.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.3), dpi=300)
    keys = [c[0] for c in conds]
    short_names = [
        "1. Phòng chuẩn\n(Cam0 Đủ sáng)",
        "2. Ban đêm IR\n(Tối 2h sáng)",
        "3. Nhòe màn trập\n(Motion Blur)",
        "4. Khuất bàn ghế\n(Che 35% dưới)",
        "5. Xoay PTZ\n(Vuốt App EZVIZ)",
        "6. Góc sát trần\n(Overhead Cam1)",
    ]
    f1_g2_on = [gen2_diag[k]["Gen2_Online_FSM_only"]["F1"] * 100 for k in keys]
    f1_g2_off = [gen2_diag[k]["Gen2_Offline_Hybrid"]["F1"] * 100 for k in keys]
    f1_g3_on = [gen3_diag[k]["Gen3_Online_Hardened"]["F1"] * 100 for k in keys]

    x = np.arange(len(keys))
    w = 0.26
    b1 = ax1.bar(x - w, f1_g2_on, w, label="Gen-2 Online (FSM cũ trước khi nâng cấp)", color="#94A3B8")
    ax1.bar(x, f1_g2_off, w, label="Gen-2 Offline Hybrid (Chưa Fine-tune/PTZ Guard)", color="#F59E0B")
    b3 = ax1.bar(x + w, f1_g3_on, w, label="Pipeline nhóm (FT YOLOv8n + FSM + NumPy TCN)", color="#16A34A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.2)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("F1-Score Thực nghiệm (%)")
    ax1.set_title("Độ bền F1-Score qua 6 Điều kiện Thực Chiến (URFD Blind Test, N=29)", fontweight="bold")
    ax1.legend(loc="upper center", fontsize=7.8, framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, "{:.1f}%".format(bar.get_height()), ha="center", fontsize=7.6, fontweight="bold", color="#14532D")
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, "{:.0f}%".format(bar.get_height()), ha="center", fontsize=7.0, color="#475569")

    neg_keys = keys[:5]
    neg_lbls = short_names[:5]
    far_g2_off = [gen2_diag[k]["Gen2_Offline_Hybrid"]["FAR"] * 100 for k in neg_keys]
    far_g5_clip = [gen3_diag[k]["Gen3_Online_Hardened"]["FAR"] * 100 for k in neg_keys]
    far_g5_live = [gen3_diag[k]["Strict_Live_ADL_FAR_T_LIE_2_5s"]["Live_ADL_FAR"] * 100 for k in neg_keys]
    nx = np.arange(len(neg_keys))
    nw = 0.25
    nb1 = ax2.bar(nx - nw, far_g2_off, nw, label="Báo giả FAR – Gen-2 (%)", color="#EF4444")
    nb2 = ax2.bar(nx, far_g5_clip, nw, label="FAR - Clip Mode (%)", color="#3B82F6")
    nb3 = ax2.bar(nx + nw, far_g5_live, nw, label="FAR - Trực tuyến T_LIE=2.5s (%)", color="#10B981")
    ax2.set_xticks(nx)
    ax2.set_xticklabels(neg_lbls, fontsize=8.3)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Tỷ lệ Báo động Giả FAR (%) — Càng thấp càng tốt")
    ax2.set_title("Tỷ lệ Báo Giả trên 17 Clip Sinh Hoạt Dài (Kể cả Không Khoanh Bed ROI)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.9, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(nb1) + list(nb2) + list(nb3):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, "{:.1f}%".format(bar.get_height()), ha="center", fontsize=7.0, fontweight="bold")

    plt.tight_layout()
    fig.savefig(res_dir / "gen2_vs_gen3_realworld_robustness.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
