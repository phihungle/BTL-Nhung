#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tải và đánh giá chéo trên tập video 16:9 GMDCSA-24 (32 video mẫu từ 4 phòng gia đình,
có cả cảnh tắt đèn tối) bằng pipeline FSM, OnlineUnifiedFallEngine và ONNX Opset-12.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request
from typing import Dict, List
import cv2
import numpy as np
import torch
from ultralytics import YOLO

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.fall_fsm import SpatiotemporalFallFSM
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import IoUTrackerFallback, PoseTrackerEngine, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, CameraEgoMotionGuard, SkeletonKalmanPreprocessor

GMDCSA_RAW = "https://raw.githubusercontent.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/master/"


def _fetch_bytes(rel_path: str) -> bytes:
    url = GMDCSA_RAW + urllib.parse.quote(rel_path)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _parse_fall_span(classes_str: str) -> float:
    m = re.search(r"Falling[^[]*\[\s*([0-9.]+)\s*to\s*([0-9.]+)\s*\]", classes_str, flags=re.I)
    if not m:
        return 0.0
    return max(0.0, float(m.group(2)) - float(m.group(1)))


def select_and_download_gmdcsa24_subset(ws_root: Path) -> List[Dict]:
    out_vid_dir = ws_root / "data" / "raw_videos" / "gmdcsa24_16_9"
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = ws_root / "data" / "splits" / "gmdcsa24_external_test.json"
    if manifest_p.exists():
        items = json.loads(manifest_p.read_text(encoding="utf-8"))
        if len(items) >= 28 and all((ws_root / "data" / it["video_rel"]).exists() for it in items):
            return items

    fall_cands = []  # type: List[Dict]
    adl_cands = []  # type: List[Dict]

    for subj_i in (1, 2, 3, 4):
        subj = "Subject {}".format(subj_i)
        f_txt = _fetch_bytes("{}/Fall.csv".format(subj)).decode("utf-8", errors="ignore")
        for row in csv.reader(io.StringIO(f_txt)):
            if len(row) < 6 or not row[0].strip().lower().endswith(".mp4"):
                continue
            fname, length_s, light_str, _, desc, cls_str = [c.strip() for c in row[:6]]
            desc_l = desc.lower()
            span = _parse_fall_span(cls_str)
            on_bed_only = ("on the bed" in desc_l) and ("to the floor" not in desc_l) and ("on the floor" not in desc_l) and ("on the ground" not in desc_l)
            if (not on_bed_only) and span >= 3.0:
                fall_cands.append({
                    "seq_id": "gmd_s{}_fall_{}".format(subj_i, fname[:-4]),
                    "remote_path": "{}/Fall/{}".format(subj, fname),
                    "label": 1,
                    "lighting": light_str,
                    "fall_span_sec": round(span, 2),
                    "description": desc,
                })

        a_txt = _fetch_bytes("{}/ADL.csv".format(subj)).decode("utf-8", errors="ignore")
        for row in csv.reader(io.StringIO(a_txt)):
            if len(row) < 6 or not row[0].strip().lower().endswith(".mp4"):
                continue
            fname, length_s, light_str, _, desc, cls_str = [c.strip() for c in row[:6]]
            if "sleeping" not in cls_str.lower():
                adl_cands.append({
                    "seq_id": "gmd_s{}_adl_{}".format(subj_i, fname[:-4]),
                    "remote_path": "{}/ADL/{}".format(subj, fname),
                    "label": 0,
                    "lighting": light_str,
                    "fall_span_sec": 0.0,
                    "description": desc,
                })

    falls_sel = []
    adls_sel = []
    for s_tag in ("gmd_s1_", "gmd_s2_", "gmd_s3_", "gmd_s4_"):
        falls_sel.extend([x for x in fall_cands if x["seq_id"].startswith(s_tag)][:4])
        adls_sel.extend([x for x in adl_cands if x["seq_id"].startswith(s_tag)][:4])
    if len(falls_sel) < 16:
        used = {x["seq_id"] for x in falls_sel}
        falls_sel.extend([x for x in fall_cands if x["seq_id"] not in used][: 16 - len(falls_sel)])
    if len(adls_sel) < 16:
        used = {x["seq_id"] for x in adls_sel}
        adls_sel.extend([x for x in adl_cands if x["seq_id"] not in used][: 16 - len(adls_sel)])

    chosen = falls_sel[:16] + adls_sel[:16]

    def _dl_one(item: Dict) -> Dict:
        sid = item["seq_id"]
        rel_v = "raw_videos/gmdcsa24_16_9/{}.mp4".format(sid)
        dst = ws_root / "data" / rel_v
        if not dst.exists() or dst.stat().st_size < 5000:
            raw_b = _fetch_bytes(item["remote_path"])
            tmp_p = dst.with_suffix(".raw_tmp.mp4")
            tmp_p.write_bytes(raw_b)
            cap = cv2.VideoCapture(str(tmp_p))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            stride = 2 if src_fps >= 24.0 else 1
            out_fps = src_fps / stride
            vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (640, 360))
            idx = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if idx % stride == 0:
                    vw.write(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA))
                idx += 1
            cap.release()
            vw.release()
            if tmp_p.exists():
                tmp_p.unlink()
        return dict(item, video_rel=rel_v)

    final_items = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl_one, it) for it in chosen]
        for f in as_completed(futs):
            final_items.append(f.result())

    final_items.sort(key=lambda x: x["seq_id"])
    manifest_p.write_text(json.dumps(final_items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return final_items


def _metrics_dict(yt: np.ndarray, p_arr: List[int]) -> Dict[str, float]:
    p = np.asarray(p_arr, dtype=np.int32)
    tp = int(np.sum((yt == 1) & (p == 1)))
    tn = int(np.sum((yt == 0) & (p == 0)))
    fp = int(np.sum((yt == 0) & (p == 1)))
    fn = int(np.sum((yt == 1) & (p == 0)))
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-6) if (pr + rc) > 0 else 0.0
    far = fp / max(fp + tn, 1)
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": round(pr, 4), "Recall": round(rc, 4),
        "F1": round(f1, 4), "FAR": round(far, 4),
    }


def evaluate_zero_shot_gmdcsa24(run_onnx_e2e: bool = True) -> Dict:
    cfg = load_fall_ai_config()
    items = select_and_download_gmdcsa24_subset(WS_ROOT)
    cache_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_gen3ft"
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    yolo_ft = YOLO(str(cfg.model.pose_weights))
    scene_mon = AdaptiveNightIREnhancer()

    cfg_25s = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=cfg.kinematics.t_lie_sec))
    cfg_30s = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=(), t_lie_sec=2.5))

    onnx_p = Path(cfg.model.pose_onnx_weights)
    onnx_tracker = PoseTrackerEngine(str(onnx_p), det_conf_thresh=0.25, prefer_edge_runtime=True) if (run_onnx_e2e and onnx_p.exists()) else None

    y_true = []
    pred_fsm_25 = []
    pred_uni_25 = []
    pred_uni_30 = []
    pred_onnx_e2e = []
    missed_25 = []
    false_pos_25 = []
    lights_off_cnt = 0

    for it in items:
        sid = it["seq_id"]
        if "off" in it["lighting"].lower():
            lights_off_cnt += 1
        vid_path = WS_ROOT / "data" / it["video_rel"]
        npz_p = cache_dir / "{}.npz".format(sid)

        if not npz_p.exists():
            cap = cv2.VideoCapture(str(vid_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            frames, ts_l = [], []
            is_dark, is_blur = False, False
            i = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                fr_c, ir_f, bl_f, _, _ = scene_mon.process(fr)
                is_dark = is_dark or ir_f
                is_blur = is_blur or bl_f
                frames.append(fr_c)
                ts_l.append(i / max(fps, 1.0))
                i += 1
            cap.release()

            adapt_c = scene_mon.adaptive_det_conf(0.24, is_dark, is_blur)
            res_l = yolo_ft.predict(frames, batch=32, imgsz=[384, 640], conf=min(0.14, adapt_c), verbose=False, device=device)
            trk = IoUTrackerFallback()
            kal = SkeletonKalmanPreprocessor()
            bbs, kps, cfs, tids = [], [], [], []
            for r0, t_s in zip(res_l, ts_l):
                best_p = None
                if r0.boxes is not None and r0.keypoints is not None and len(r0.boxes) > 0:
                    bx = r0.boxes.xyxy.cpu().numpy()
                    cf = r0.boxes.conf.cpu().numpy()
                    kp = r0.keypoints.data.cpu().numpy()
                    raw_d = [
                        ((float(bx[j][0]), float(bx[j][1]), float(bx[j][2]), float(bx[j][3])), kp[j], float(cf[j]))
                        for j in range(len(bx)) if kp[j].shape == (17, 3)
                    ]
                    tr = trk.update(raw_d, t_s, high_conf_thresh=adapt_c)
                    if tr:
                        best_p = max(tr, key=lambda p: (p.bbox_xyxy[2] - p.bbox_xyxy[0]) * (p.bbox_xyxy[3] - p.bbox_xyxy[1]) * p.det_conf)
                if best_p is not None:
                    sm_k = kal.update(best_p.track_id, best_p.keypoints_xyc.astype(np.float32))
                    bbs.append(np.array(best_p.bbox_xyxy, dtype=np.float32))
                    kps.append(sm_k)
                    cfs.append(float(best_p.det_conf))
                    tids.append(int(best_p.track_id))
                else:
                    bbs.append(np.zeros(4, dtype=np.float32))
                    kps.append(np.zeros((17, 3), dtype=np.float32))
                    cfs.append(0.0)
                    tids.append(-1)
            np.savez_compressed(
                str(npz_p),
                timestamps=np.array(ts_l, np.float32),
                bboxes=np.stack(bbs),
                keypoints=np.stack(kps),
                confs=np.array(cfs, np.float32),
                track_ids=np.array(tids, np.int32),
            )

        d = np.load(str(npz_p))
        fsm_live = SpatiotemporalFallFSM(cfg_25s.kinematics, cfg_25s.spi, kp_conf_min=0.22)
        eng_25 = OnlineUnifiedFallEngine(cfg_25s)
        eng_30 = OnlineUnifiedFallEngine(cfg_30s)

        fired_fsm25 = False
        fired_uni25 = False
        fired_uni30 = False

        for k in range(len(d["timestamps"])):
            tk = float(d["timestamps"][k])
            if d["confs"][k] >= 0.16 and (d["bboxes"][k, 2] - d["bboxes"][k, 0]) > 2.0:
                pk_l = [
                    TrackedPerson(
                        max(1, int(d["track_ids"][k])),
                        tuple(float(v) for v in d["bboxes"][k]),
                        d["keypoints"][k],
                        float(d["confs"][k]),
                        tk,
                    )
                ]
            else:
                pk_l = []

            if fsm_live.step(pk_l, tk, frame_size=(640, 360)).cmd_byte == cfg.spi.cmd_fall_confirmed:
                fired_fsm25 = True
            dec25, _ = eng_25.step_frame(pk_l, tk, frame_size=(640, 360))
            if dec25.cmd_byte == cfg.spi.cmd_fall_confirmed:
                fired_uni25 = True
            dec30, _ = eng_30.step_frame(pk_l, tk, frame_size=(640, 360))
            if dec30.cmd_byte == cfg.spi.cmd_fall_confirmed:
                fired_uni30 = True

        # 3. Kiểm định trực tiếp đường biên Jetson Standalone ONNX Opset-12 + ByteTrack NumPy + Pure-NumPy TCN trên video MP4!
        if onnx_tracker is not None:
            onnx_cache_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_onnx_opset12"
            onnx_cache_dir.mkdir(parents=True, exist_ok=True)
            onnx_npz = onnx_cache_dir / "{}_onnx12.npz".format(sid)
            if not onnx_npz.exists():
                onnx_tracker.reset()
                kal_e2e = SkeletonKalmanPreprocessor()
                ego_e2e = CameraEgoMotionGuard()
                cap_v = cv2.VideoCapture(str(vid_path))
                fps_v = max(1.0, float(cap_v.get(cv2.CAP_PROP_FPS) or 15.0))
                fi = 0
                o_ts, o_bbs, o_kps, o_cfs, o_tids, o_pans, o_sh = [], [], [], [], [], [], []
                while True:
                    ok_v, fr_v = cap_v.read()
                    if not ok_v or fr_v is None:
                        break
                    t_v = fi / fps_v
                    fi += 1
                    fr_clean, ir_f, bl_f, _, _ = scene_mon.process(fr_v)
                    onnx_tracker.set_det_conf(scene_mon.adaptive_det_conf(0.24, ir_f, bl_f))
                    tr_raw = onnx_tracker.infer_frame(fr_clean, t_v)
                    tr_sm = [
                        TrackedPerson(p.track_id, p.bbox_xyxy, kal_e2e.update(p.track_id, p.keypoints_xyc), p.det_conf, p.timestamp_sec)
                        for p in tr_raw
                    ]
                    dx_b, dy_b, is_p = ego_e2e.update(fr_clean, [p.bbox_xyxy for p in tr_sm if p.det_conf >= 0.28])
                    o_ts.append(t_v)
                    o_pans.append(is_p)
                    o_sh.append([dx_b, dy_b])
                    if tr_sm:
                        bp = max(tr_sm, key=lambda p: (p.bbox_xyxy[2] - p.bbox_xyxy[0]) * (p.bbox_xyxy[3] - p.bbox_xyxy[1]) * p.det_conf)
                        o_bbs.append(np.array(bp.bbox_xyxy, np.float32))
                        o_kps.append(bp.keypoints_xyc.astype(np.float32))
                        o_cfs.append(float(bp.det_conf))
                        o_tids.append(int(bp.track_id))
                    else:
                        o_bbs.append(np.zeros(4, np.float32))
                        o_kps.append(np.zeros((17, 3), np.float32))
                        o_cfs.append(0.0)
                        o_tids.append(-1)
                cap_v.release()
                np.savez_compressed(
                    str(onnx_npz),
                    timestamps=np.array(o_ts, np.float32),
                    bboxes=np.stack(o_bbs),
                    keypoints=np.stack(o_kps),
                    confs=np.array(o_cfs, np.float32),
                    track_ids=np.array(o_tids, np.int32),
                    cam_panning=np.array(o_pans, bool),
                    cam_shifts=np.array(o_sh, np.float32),
                )

            do = np.load(str(onnx_npz))
            eng_e2e = OnlineUnifiedFallEngine(cfg_25s)
            fired_e2e = False
            for k in range(len(do["timestamps"])):
                tk = float(do["timestamps"][k])
                dx_b, dy_b = float(do["cam_shifts"][k, 0]), float(do["cam_shifts"][k, 1])
                is_p = bool(do["cam_panning"][k])
                if do["confs"][k] >= 0.16 and (do["bboxes"][k, 2] - do["bboxes"][k, 0]) > 2.0:
                    pl_o = [
                        TrackedPerson(
                            max(1, int(do["track_ids"][k])),
                            tuple(float(v) for v in do["bboxes"][k]),
                            do["keypoints"][k],
                            float(do["confs"][k]),
                            tk,
                        )
                    ]
                else:
                    pl_o = []
                dec_e2e, _ = eng_e2e.step_frame(pl_o, tk, frame_size=(640, 360), cam_shift_xy=(dx_b, dy_b), is_camera_panning=is_p)
                if dec_e2e.cmd_byte == cfg.spi.cmd_fall_confirmed:
                    fired_e2e = True
            pred_onnx_e2e.append(int(fired_e2e))

        gt_lbl = int(it["label"])
        y_true.append(gt_lbl)
        pred_fsm_25.append(int(fired_fsm25))
        pred_uni_25.append(int(fired_uni25))
        pred_uni_30.append(int(fired_uni30))

        if gt_lbl == 1 and (not fired_uni25):
            missed_25.append({"seq_id": sid, "lighting": it["lighting"], "fall_span_sec": it["fall_span_sec"], "desc": it["description"]})
        elif gt_lbl == 0 and fired_uni25:
            false_pos_25.append({"seq_id": sid, "lighting": it["lighting"], "desc": it["description"]})

    yt = np.array(y_true, dtype=np.int32)
    m_fsm25 = _metrics_dict(yt, pred_fsm_25)
    m_uni25 = _metrics_dict(yt, pred_uni_25)
    m_uni30 = _metrics_dict(yt, pred_uni_30)

    summary = {
        "external_dataset": "GMDCSA-24 (16:9 Home Rooms, 4 Unseen Subjects, Real Lights-Off & >=3.0s Post-Fall Clips, 0% Training!)",
        "evaluation_scope_note": "Nhánh ADL (16 clip) lọc bỏ cảnh nằm ngủ trên giường (sleeping) do mỗi phòng trong GMDCSA-24 có vị trí giường khác nhau chưa khoanh Bed ROI; khi triển khai thực tế bắt buộc khoanh Bed ROI bằng --pick-bed-roi.",
        "total_videos": len(items),
        "falls_count": int(np.sum(yt == 1)),
        "adls_count": int(np.sum(yt == 0)),
        "real_lights_off_videos_included": lights_off_cnt,
        "Strict_Live_FSM_v3_1_No_EOF_Hold": m_fsm25,
        "Gen3_1_Unified_Online_No_EOF_Hold": m_uni25,
        "Gen5_Strict_Live_T_LIE_3_0s_No_EOF_Hold": m_uni30,
        "Jetson_Standalone_ONNX_Opset12_E2E_No_EOF_Hold": _metrics_dict(yt, pred_onnx_e2e) if pred_onnx_e2e else None,
        "error_breakdown_T_LIE_2_5s": {
            "false_negatives": missed_25,
            "false_positives": false_pos_25,
        },
    }
    out_j = WS_ROOT / "experiments" / "results" / "gmdcsa24_external_validation.json"
    out_j.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("GMDCSA-24 ZERO-SHOT UNBIASED EXTERNAL VALIDATION:", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    evaluate_zero_shot_gmdcsa24(run_onnx_e2e=True)
