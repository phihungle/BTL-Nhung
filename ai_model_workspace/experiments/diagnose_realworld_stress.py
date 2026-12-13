#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo mức suy giảm của mô hình baseline trên tập test URFD (N=29) dưới các điều kiện nhiễu:
ánh sáng yếu/IR, mờ chuyển động (motion blur), che khuất phần thân dưới, xoay camera PTZ và góc trần.
"""

import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional
import cv2
import numpy as np
import torch
from ultralytics import YOLO

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.fall_fsm import SpatiotemporalFallFSM
from src.hybrid_fall_classifier import CalibratedHybridModel, extract_sequence_features
from src.pose_tracker import TrackedPerson


def deg_night_ir_lowlight(fr: np.ndarray, fi: int, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng phòng ngủ tắt đèn lúc 2h sáng: ảnh đơn sắc IR tối mờ, tương phản thấp + nhiễu hạt CMOS."""
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    dim = np.power(gray, 2.5) * 72.0 + 6.0
    noise = rng.normal(0.0, 7.5, size=gray.shape).astype(np.float32)
    out = np.clip(dim + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def deg_motion_blur(fr: np.ndarray, fi: int, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng nhòe chuyển động dọc/chéo khi người rơi nhanh dưới tốc độ màn trập chậm 1/15s."""
    ksize = 15
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    for k in range(ksize):
        kernel[k, min(ksize - 1, k // 2 + 4)] = 1.0 / ksize
    blurred = cv2.filter2D(fr, -1, kernel)
    return blurred


def deg_furniture_occlusion(fr: np.ndarray, fi: int, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng bàn trà / thành giường che kín 35% dưới khung hình (che hông, gối, cổ chân khi ngã)."""
    out = fr.copy()
    h, w = out.shape[:2]
    y_occ = int(0.65 * h)
    # Khối nội thất màu gỗ nâu xám chắn ngang tiền cảnh
    out[y_occ:, :] = (58, 72, 92)
    cv2.line(out, (0, y_occ), (w, y_occ), (35, 45, 60), 3)
    return out


def deg_ptz_camera_tilt(fr: np.ndarray, fi: int, rng: np.random.Generator) -> np.ndarray:
    """Mô phỏng mô-tơ PTZ của EZVIZ C6N Pro vô tình xoay ngửa lên 12° trong 0.6s (làm người trôi tụt xuống ảnh!)."""
    h, w = fr.shape[:2]
    # Tại frame 12..22 (0.8s..1.47s), camera xoay lên khiến toàn bộ cảnh dịch xuống +115 px
    if 12 <= fi <= 22:
        shift_y = int(115.0 * (fi - 12) / 10.0)
    elif fi > 22:
        shift_y = 115
    else:
        shift_y = 0
    M = np.float32([[1, 0, 0], [0, 1, shift_y]])
    return cv2.warpAffine(fr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def extract_and_eval_gen2(
    items: List[Dict],
    model_yolo: YOLO,
    hybrid_gen2: CalibratedHybridModel,
    cfg,
    transform_fn: Optional[Callable],
    cache_dir: Path,
    video_key: str = "video_rel",
) -> Dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)

    y_true, preds_fsm, preds_hyb, det_rates = [], [], [], []
    for it in items:
        sid = it["seq_id"]
        npz_p = cache_dir / f"{sid}.npz"
        if not npz_p.exists():
            if hasattr(model_yolo, "predictor") and model_yolo.predictor is not None:
                model_yolo.predictor.trackers = []
            cap = cv2.VideoCapture(str(WS_ROOT / "data" / it[video_key]))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            stride = 2 if src_fps >= 24.0 else 1
            raw_i = 0
            step_i = 0
            ts_l, bb_l, kp_l, cf_l, tid_l = [], [], [], [], []
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if raw_i % stride != 0:
                    raw_i += 1
                    continue
                t_s = raw_i / src_fps
                raw_i += 1
                if transform_fn is not None:
                    fr = transform_fn(fr, step_i, rng)
                step_i += 1
                res = model_yolo.track(fr, persist=True, tracker="bytetrack.yaml", conf=0.15, verbose=False, device=device)
                r0 = res[0] if res else None
                ts_l.append(t_s)
                if r0 is not None and r0.boxes is not None and r0.keypoints is not None and len(r0.boxes) > 0:
                    boxes = r0.boxes.xyxy.cpu().numpy()
                    confs = r0.boxes.conf.cpu().numpy()
                    kps = r0.keypoints.data.cpu().numpy()
                    tids = r0.boxes.id.int().cpu().numpy() if r0.boxes.id is not None else np.arange(1, len(boxes) + 1)
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) * confs
                    bj = int(np.argmax(areas))
                    bb_l.append(boxes[bj].astype(np.float32))
                    kp_l.append(kps[bj].astype(np.float32))
                    cf_l.append(float(confs[bj]))
                    tid_l.append(int(tids[bj]))
                else:
                    bb_l.append(np.zeros(4, dtype=np.float32))
                    kp_l.append(np.zeros((17, 3), dtype=np.float32))
                    cf_l.append(0.0)
                    tid_l.append(-1)
            cap.release()
            np.savez_compressed(
                npz_p,
                timestamps=np.array(ts_l, dtype=np.float32),
                bboxes=np.stack(bb_l, axis=0),
                keypoints=np.stack(kp_l, axis=0),
                confs=np.array(cf_l, dtype=np.float32),
                track_ids=np.array(tid_l, dtype=np.int32),
            )

        d = np.load(npz_p)
        det_rates.append(float(np.mean(d["confs"] >= 0.25)))
        feats = extract_sequence_features(npz_p, cfg)
        preds_fsm.append(int(feats[-1] >= 0.5))
        preds_hyb.append(int(hybrid_gen2.predict(feats)[0]))
        y_true.append(int(it["label"]))

    yt = np.array(y_true)
    pf = np.array(preds_fsm)
    ph = np.array(preds_hyb)

    def _m(y, p):
        tp = int(np.sum((y == 1) & (p == 1)))
        tn = int(np.sum((y == 0) & (p == 0)))
        fp = int(np.sum((y == 0) & (p == 1)))
        fn = int(np.sum((y == 1) & (p == 0)))
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-6) if (pr + rc) > 0 else 0.0
        far = fp / max(fp + tn, 1)
        return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Precision": round(pr, 4), "Recall": round(rc, 4), "F1": round(f1, 4), "FAR": round(far, 4)}

    return {
        "avg_pose_det_rate": round(float(np.mean(det_rates)), 4),
        "Gen2_Online_FSM_only": _m(yt, pf),
        "Gen2_Offline_Hybrid": _m(yt, ph),
    }


def main() -> int:
    cfg = load_fall_ai_config()
    cfg_eval = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.0))
    with open(WS_ROOT / "data" / "splits" / "urfd_real_splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    test_items = splits["test"]

    hybrid_gen2 = CalibratedHybridModel.load_json(WS_ROOT / "models" / "checkpoints" / "hybrid_urfd_classifier.json")
    model_yolo = YOLO(str(cfg.model.pose_weights))
    pose_root = WS_ROOT / "data" / "pose_sequences"

    report = {}
    report["1_clean_room_cam0"] = extract_and_eval_gen2(test_items, model_yolo, hybrid_gen2, cfg_eval, None, pose_root / "urfd_yolov8n")
    report["2_night_ir_lowlight"] = extract_and_eval_gen2(test_items, model_yolo, hybrid_gen2, cfg_eval, deg_night_ir_lowlight, pose_root / "stress_night_ir")
    report["3_fast_motion_blur"] = extract_and_eval_gen2(test_items, model_yolo, hybrid_gen2, cfg_eval, deg_motion_blur, pose_root / "stress_motion_blur")
    report["4_furniture_occlusion"] = extract_and_eval_gen2(test_items, model_yolo, hybrid_gen2, cfg_eval, deg_furniture_occlusion, pose_root / "stress_occlusion")
    report["5_ptz_camera_tilt"] = extract_and_eval_gen2(test_items, model_yolo, hybrid_gen2, cfg_eval, deg_ptz_camera_tilt, pose_root / "stress_ptz_tilt")

    # 6. Overhead 90-deg ceiling camera (URFD cam1 Test split falls: 12 falls)
    cam1_test = [
        {"seq_id": it["seq_id"], "video_rel": f"raw_videos/urfd_cam1_rgb/{it['seq_id']}_cam1_rgb.mp4", "label": 1}
        for it in test_items if it["label"] == 1
    ]
    report["6_ceiling_overhead_cam1"] = extract_and_eval_gen2(cam1_test, model_yolo, hybrid_gen2, cfg_eval, None, pose_root / "urfd_cam1_yolov8n")

    out_p = WS_ROOT / "experiments" / "results" / "gen2_realworld_stress_diagnosis.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in report.items():
        print(f"{k:26s} -> det={v['avg_pose_det_rate']:.3f} | OnlineFSM={v['Gen2_Online_FSM_only']} | OfflineHyb={v['Gen2_Offline_Hybrid']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
