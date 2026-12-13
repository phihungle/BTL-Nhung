#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đánh giá pipeline biên (ONNX Opset-12 + ByteTrack + Kalman + OnlineUnifiedFallEngine)
trên tập GMDCSA-24 (32 video 16:9) và tập URFD (29 Test / 70 Full) với cấu hình có và không có Bed ROI.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import PoseTrackerEngine, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor

# Vùng mặt đệm ghế sofa/nệm góc phải phòng thực nghiệm URFD (x=0.67..0.99, y=0.68..0.99)
URFD_COUCH_BED_ROI = (
    ((0.67, 0.68), (0.99, 0.68), (0.99, 0.99), (0.67, 0.99)),
)


def _extract_one_urfd_multitrack(args_tup: Tuple[str, str, str, str]) -> str:
    sid, vid_path_str, out_npz_str, onnx_path_str = args_tup
    out_p = Path(out_npz_str)
    if out_p.exists() and out_p.stat().st_size > 1000:
        return sid

    try:
        cv2.setNumThreads(2)
    except Exception:
        pass

    tracker = PoseTrackerEngine(onnx_path_str, det_conf_thresh=0.25, prefer_edge_runtime=True)
    enh = AdaptiveNightIREnhancer()
    kal = SkeletonKalmanPreprocessor()

    cap = cv2.VideoCapture(vid_path_str)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = 2 if fps >= 24.0 else 1

    ts_list = []  # type: List[float]
    frame_offsets = [0]
    tids_flat = []  # type: List[int]
    bbs_flat = []  # type: List[np.ndarray]
    kps_flat = []  # type: List[np.ndarray]
    cfs_flat = []  # type: List[float]

    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if idx % stride == 0:
            t_s = idx / max(fps, 1.0)
            ts_list.append(t_s)
            _, ir_f, bl_f, _, _ = enh.process_periodic(fr, 15)
            tracker.set_det_conf(enh.adaptive_det_conf(0.24, ir_f, bl_f))
            tr_raw = tracker.infer_frame(fr, t_s)
            for p in tr_raw:
                sm_kp = kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=t_s)
                tids_flat.append(int(p.track_id))
                bbs_flat.append(np.array(p.bbox_xyxy, dtype=np.float32))
                kps_flat.append(sm_kp.astype(np.float32))
                cfs_flat.append(float(p.det_conf))
            frame_offsets.append(len(tids_flat))
        idx += 1
    cap.release()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_p),
        timestamps=np.array(ts_list, dtype=np.float32),
        frame_offsets=np.array(frame_offsets, dtype=np.int32),
        track_ids=np.array(tids_flat, dtype=np.int32),
        bboxes=np.stack(bbs_flat, axis=0) if bbs_flat else np.zeros((0, 4), dtype=np.float32),
        keypoints=np.stack(kps_flat, axis=0) if kps_flat else np.zeros((0, 17, 3), dtype=np.float32),
        confs=np.array(cfs_flat, dtype=np.float32),
    )
    return sid


def _calc_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = (2.0 * pr * rc / max(pr + rc, 1e-9)) if (pr + rc) > 0 else 0.0
    far = fp / max(fp + tn, 1)
    acc = (tp + tn) / max(len(yt), 1)
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(acc, 4),
        "Precision": round(pr, 4),
        "Recall": round(rc, 4),
        "F1": round(f1, 4),
        "FAR": round(far, 4),
    }


def _eval_urfd_multitrack_items(
    items: List[Dict],
    cache_dir: Path,
    cfg_eval,
    use_eof_hold: bool = True,
) -> Tuple[Dict[str, float], List[str], List[str], Dict[str, Dict[str, int]]]:
    y_true, y_pred = [], []
    fp_list, fn_list = [], []
    slice_counts = {}  # type: Dict[str, Dict[str, int]]

    for it in items:
        sid = it["seq_id"]
        lbl = int(it["label"])
        sc = str(it.get("scenario", "fall" if lbl == 1 else "adl"))
        d = np.load(str(cache_dir / "{}_mt_onnx12.npz".format(sid)))
        ts = d["timestamps"]
        offs = d["frame_offsets"]
        tids = d["track_ids"]
        bbs = d["bboxes"]
        kps = d["keypoints"]
        cfs = d["confs"]

        eng = OnlineUnifiedFallEngine(cfg_eval)
        fired = False
        for k in range(len(ts)):
            tk = float(ts[k])
            s_i, e_i = int(offs[k]), int(offs[k + 1])
            pl = [
                TrackedPerson(
                    int(tids[j]),
                    (float(bbs[j, 0]), float(bbs[j, 1]), float(bbs[j, 2]), float(bbs[j, 3])),
                    kps[j],
                    float(cfs[j]),
                    tk,
                )
                for j in range(s_i, e_i)
                if float(cfs[j]) >= 0.16 and (float(bbs[j, 2]) - float(bbs[j, 0])) > 2.0
            ]
            dec, _ = eng.step_frame(pl, tk, frame_size=(640, 480))
            if dec.cmd_byte == cfg_eval.spi.cmd_fall_confirmed:
                fired = True

        if (not fired) and use_eof_hold and len(ts) > 0:
            if eng.fsm.has_unrecovered_impact_at_eof(float(ts[-1])):
                fired = True

        y_true.append(lbl)
        y_pred.append(int(fired))
        rec_sc = slice_counts.setdefault(sc, {"total": 0, "triggered": 0})
        rec_sc["total"] += 1
        if fired:
            rec_sc["triggered"] += 1
        if lbl == 0 and fired:
            fp_list.append("{}({})".format(sid, sc))
        elif lbl == 1 and (not fired):
            fn_list.append(sid)

    return _calc_metrics(y_true, y_pred), fp_list, fn_list, slice_counts


def main() -> int:
    cfg = load_fall_ai_config()
    splits = json.loads((WS_ROOT / "data" / "splits" / "urfd_real_splits.json").read_text(encoding="utf-8"))
    all_items = splits["train"] + splits["val"] + splits["test"]
    test_items = splits["test"]

    cache_dir = WS_ROOT / "data" / "pose_sequences" / "urfd_onnx12_multitrack"
    cache_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = str(cfg.model.pose_onnx_weights)

    jobs = []
    for it in all_items:
        sid = it["seq_id"]
        out_p = cache_dir / "{}_mt_onnx12.npz".format(sid)
        if not out_p.exists() or out_p.stat().st_size <= 1000:
            jobs.append((sid, str(WS_ROOT / "data" / it["video_rel"]), str(out_p), onnx_path))

    if jobs:
        print("Extracting Multi-Track ONNX Opset-12 poses for {} URFD videos (4 workers)...".format(len(jobs)))
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_extract_one_urfd_multitrack, jb) for jb in jobs]
            done_c = 0
            for f in as_completed(futs):
                _ = f.result()
                done_c += 1
                if done_c % 15 == 0 or done_c == len(jobs):
                    print("  Extracted {}/{} videos".format(done_c, len(jobs)))

    cfg_no_bed = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0))
    cfg_with_bed = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=URFD_COUCH_BED_ROI, t_lie_sec=2.0))

    m_te_nobed, fp_te_nb, fn_te_nb, sl_te_nb = _eval_urfd_multitrack_items(test_items, cache_dir, cfg_no_bed, True)
    m_te_bed, fp_te_b, fn_te_b, _ = _eval_urfd_multitrack_items(test_items, cache_dir, cfg_with_bed, True)

    m_all_nobed, fp_all_nb, fn_all_nb, sl_all_nb = _eval_urfd_multitrack_items(all_items, cache_dir, cfg_no_bed, True)
    m_all_bed, fp_all_b, fn_all_b, sl_all_b = _eval_urfd_multitrack_items(all_items, cache_dir, cfg_with_bed, True)

    # Also compute strict live ADL FAR (No-EOF-Hold, T_LIE=2.1s) on all 40 URFD ADLs
    cfg_live_nb = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=cfg.kinematics.t_lie_sec))
    cfg_live_b = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=URFD_COUCH_BED_ROI, t_lie_sec=cfg.kinematics.t_lie_sec))
    adls_all = [x for x in all_items if int(x["label"]) == 0]
    m_adl_live_nb, fp_adl_live_nb, _, sl_adl_live_nb = _eval_urfd_multitrack_items(adls_all, cache_dir, cfg_live_nb, False)
    m_adl_live_b, fp_adl_live_b, _, _ = _eval_urfd_multitrack_items(adls_all, cache_dir, cfg_live_b, False)

    gmd_json_p = WS_ROOT / "experiments" / "results" / "gmdcsa24_external_validation.json"
    gmd_data = json.loads(gmd_json_p.read_text(encoding="utf-8")) if gmd_json_p.exists() else {}

    report = {
        "evaluation_backend": "Jetson Standalone ONNX Opset-12 (yolov8n-pose-gen3-ft.onnx) + ByteTrack 2-Stage + OnlineUnifiedFallEngine",
        "gmdcsa24_zero_shot_32_videos": gmd_data.get("Jetson_Standalone_ONNX_Opset12_E2E_No_EOF_Hold"),
        "urfd_blind_test_29_no_bed_roi": {"metrics": m_te_nobed, "FP": fp_te_nb, "FN": fn_te_nb},
        "urfd_blind_test_29_with_bed_roi": {"metrics": m_te_bed, "FP": fp_te_b, "FN": fn_te_b},
        "urfd_full_70_no_bed_roi": {"metrics": m_all_nobed, "FP": fp_all_nb, "FN": fn_all_nb, "slices": sl_all_nb},
        "urfd_full_70_with_bed_roi": {"metrics": m_all_bed, "FP": fp_all_b, "FN": fn_all_b, "slices": sl_all_b},
        "urfd_40_adls_strict_live_T_LIE_2_1s": {
            "no_bed_roi": {"FAR": m_adl_live_nb["FAR"], "FP": fp_adl_live_nb, "slices": sl_adl_live_nb},
            "with_bed_roi": {"FAR": m_adl_live_b["FAR"], "FP": fp_adl_live_b},
        },
    }

    out_json = WS_ROOT / "experiments" / "results" / "standard_room_benchmarks.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== STANDARD ROOM BENCHMARKS (JETSON ONNX OPSET-12 MULTI-TRACK) ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
