#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tải đầy đủ tập GMDCSA-24 (4 phòng, chia độc lập theo Subject: S1+S2 Train / S3 Val / S4 Test)
và huấn luyện lại mạng CausalFallTCN (W=75 frame @ 15 Hz), xuất trọng số .pt và .npz thuần NumPy.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import load_fall_ai_config
from src.pose_tracker import IoUTrackerFallback, PoseTrackerEngine
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor
from src.temporal_seq_net import (
    CausalFallTCN,
    NUM_CHANNELS,
    OnlineCausalTCNPredictor,
    SEQ_WIN_FRAMES,
    export_tcn_pt_to_npz,
    sequence_to_causal_channels,
)

GMDCSA_RAW = "https://raw.githubusercontent.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/master/"


def _fetch_bytes(rel_path: str, retries: int = 3) -> bytes:
    url = GMDCSA_RAW + urllib.parse.quote(rel_path)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=35) as r:
                return r.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError("Failed to fetch {}: {}".format(rel_path, last_err))


def _parse_fall_interval(cls_str: str, vid_dur_sec: float = 0.0) -> Tuple[float, float]:
    matches = re.findall(
        r"\bFall(?:ing)?\b[^;\[]*\[\s*([0-9.]+)\s*(?:to|-|\s+)\s*([0-9.]+)\s*\]",
        cls_str,
        flags=re.I,
    )
    if matches:
        t1 = min(float(a) for a, _ in matches)
        t2 = max(float(b) for _, b in matches)
        if vid_dur_sec > 0.0:
            t2 = min(t2, float(vid_dur_sec))
        return (round(t1, 2), round(max(t1, t2), 2))
    if re.search(r"\bFall(?:ing)?\b", cls_str, flags=re.I):
        other_matches = re.findall(r"\[\s*([0-9.]+)\s*(?:to|-|\s+)\s*([0-9.]+)\s*\]", cls_str, flags=re.I)
        ends = [float(b) for _, b in other_matches]
        t_start = max(ends) if (ends and (vid_dur_sec <= 0.0 or max(ends) <= vid_dur_sec - 0.5)) else 0.0
        t_end = round(vid_dur_sec, 2) if vid_dur_sec > t_start else round(t_start + 3.0, 2)
        return (round(t_start, 2), max(round(t_start, 2), t_end))
    return (0.0, 0.0)


def _classify_adl_slice(desc: str, cls_str: str) -> str:
    txt = (desc + " " + cls_str).lower()
    if "sleeping" in cls_str.lower() or "sleeping" in desc.lower():
        if "floor" in desc.lower() or "ground" in desc.lower():
            return "adl_sleeping_floor"
        return "adl_sleeping_bed"
    if "push-up" in txt or "push up" in txt:
        return "adl_pushup"
    if "floor" in txt or "ground" in txt:
        if "pick" in txt:
            return "adl_bend_pickup"
        if "sitting" in txt or "sit" in txt:
            return "adl_sitting_floor"
    if "yoga" in txt or "bend" in txt or "pick" in txt or "exercis" in txt:
        return "adl_bend_exercise"
    return "adl_daily_sit_walk"


def download_full_gmdcsa24(ws_root: Path) -> Dict:
    out_vid_dir = ws_root / "data" / "raw_videos" / "gmdcsa24_16_9"
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = ws_root / "data" / "splits" / "gmdcsa24_full_splits.json"

    if manifest_p.exists():
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        all_need = data.get("train", []) + data.get("val", []) + data.get("test", [])
        if len(all_need) >= 140 and all((ws_root / "data" / it["video_rel"]).exists() for it in all_need):
            print("[CACHE] Loaded existing full GMDCSA-24 manifest ({} clips).".format(len(all_need)))
            return data

    all_items = []  # type: List[Dict]
    bed_only_excluded = []  # type: List[Dict]

    for subj_i in (1, 2, 3, 4):
        subj = "Subject {}".format(subj_i)
        # Fall.csv
        f_txt = _fetch_bytes("{}/Fall.csv".format(subj)).decode("utf-8", errors="ignore")
        for row in csv.reader(io.StringIO(f_txt)):
            if len(row) < 6 or not row[0].strip().lower().endswith(".mp4"):
                continue
            fname, length_s, light_str, _, desc, cls_str = [c.strip() for c in row[:6]]
            desc_l = desc.lower()
            t1, t2 = _parse_fall_interval(cls_str)
            span = max(0.0, t2 - t1)
            on_bed_only = (
                ("on the bed" in desc_l)
                and ("to the floor" not in desc_l)
                and ("on the floor" not in desc_l)
                and ("on the ground" not in desc_l)
                and ("to the ground" not in desc_l)
            )
            rec = {
                "seq_id": "gmd_s{}_fall_{}".format(subj_i, fname[:-4]),
                "subject": subj_i,
                "remote_path": "{}/Fall/{}".format(subj, fname),
                "video_rel": "raw_videos/gmdcsa24_16_9/gmd_s{}_fall_{}.mp4".format(subj_i, fname[:-4]),
                "label": 1,
                "scenario": "fall_from_bed_to_floor" if ("from the bed" in desc_l or "from bed" in desc_l) else "fall_floor",
                "lighting": light_str,
                "is_dark": ("off" in light_str.lower() or "night" in light_str.lower()),
                "fall_start_sec": round(t1, 2),
                "fall_end_sec": round(t2, 2),
                "fall_span_sec": round(span, 2),
                "description": desc,
                "classes_raw": cls_str,
            }
            if on_bed_only:
                bed_only_excluded.append(rec)
            else:
                all_items.append(rec)

        # ADL.csv
        a_txt = _fetch_bytes("{}/ADL.csv".format(subj)).decode("utf-8", errors="ignore")
        for row in csv.reader(io.StringIO(a_txt)):
            if len(row) < 6 or not row[0].strip().lower().endswith(".mp4"):
                continue
            fname, length_s, light_str, _, desc, cls_str = [c.strip() for c in row[:6]]
            sc = _classify_adl_slice(desc, cls_str)
            all_items.append({
                "seq_id": "gmd_s{}_adl_{}".format(subj_i, fname[:-4]),
                "subject": subj_i,
                "remote_path": "{}/ADL/{}".format(subj, fname),
                "video_rel": "raw_videos/gmdcsa24_16_9/gmd_s{}_adl_{}.mp4".format(subj_i, fname[:-4]),
                "label": 0,
                "scenario": sc,
                "lighting": light_str,
                "is_dark": ("off" in light_str.lower() or "night" in light_str.lower()),
                "fall_start_sec": 0.0,
                "fall_end_sec": 0.0,
                "fall_span_sec": 0.0,
                "description": desc,
                "classes_raw": cls_str,
            })

    to_dl = [it for it in all_items if not ((ws_root / "data" / it["video_rel"]).exists() and (ws_root / "data" / it["video_rel"]).stat().st_size > 5000)]
    print("Downloading {} new GMDCSA-24 16:9 clips (out of {} total; {} already cached)...".format(len(to_dl), len(all_items), len(all_items) - len(to_dl)))

    def _dl_one(item: Dict) -> str:
        dst = ws_root / "data" / item["video_rel"]
        if dst.exists() and dst.stat().st_size > 5000:
            return item["seq_id"]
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
        return item["seq_id"]

    if to_dl:
        done_n = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_dl_one, it) for it in to_dl]
            for f in as_completed(futs):
                _ = f.result()
                done_n += 1
                if done_n % 20 == 0 or done_n == len(to_dl):
                    print("  Downloaded & standardized {}/{} clips (640x360 @ 15 FPS)".format(done_n, len(to_dl)))

    train_it = sorted([x for x in all_items if x["subject"] in (1, 2)], key=lambda x: x["seq_id"])
    val_it = sorted([x for x in all_items if x["subject"] == 3], key=lambda x: x["seq_id"])
    test_it = sorted([x for x in all_items if x["subject"] == 4], key=lambda x: x["seq_id"])

    payload = {
        "split_policy": "Zero Room/Subject Leakage: Train = Subject 1 & 2 | Val = Subject 3 | Blind Test = Subject 4",
        "counts": {
            "train_total": len(train_it),
            "train_fall": sum(1 for x in train_it if x["label"] == 1),
            "train_adl": sum(1 for x in train_it if x["label"] == 0),
            "val_total": len(val_it),
            "val_fall": sum(1 for x in val_it if x["label"] == 1),
            "val_adl": sum(1 for x in val_it if x["label"] == 0),
            "test_total": len(test_it),
            "test_fall": sum(1 for x in test_it if x["label"] == 1),
            "test_adl": sum(1 for x in test_it if x["label"] == 0),
            "bed_only_falls_excluded": len(bed_only_excluded),
        },
        "train": train_it,
        "val": val_it,
        "test": test_it,
        "bed_only_excluded": bed_only_excluded,
    }
    manifest_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved manifest:", manifest_p, "| counts:", payload["counts"])
    return payload


def extract_gpu_multitrack_sequences(items: List[Dict], out_dir: Path, weights_pt: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not ((out_dir / "{}_mt.npz".format(it["seq_id"])).exists() and (out_dir / "{}_mt.npz".format(it["seq_id"])).stat().st_size > 1000)]
    if not todo:
        print("[CACHE] All {} GPU multi-track pose sequences already exist in {}.".format(len(items), out_dir.name))
        return

    print("Extracting GPU multi-track poses for {} clips (RTX 4050 batched)...".format(len(todo)))
    device = 0 if torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(weights_pt))
    enh = AdaptiveNightIREnhancer()

    for idx_i, it in enumerate(todo, 1):
        vid_p = WS_ROOT / "data" / it["video_rel"]
        cap = cv2.VideoCapture(str(vid_p))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        frames = []
        ts_list = []
        dark_flags = []
        blur_flags = []
        k = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            _, ir_f, bl_f, _, _ = enh.process_periodic(fr, 15)
            frames.append(fr)
            ts_list.append(k / max(fps, 1.0))
            dark_flags.append(ir_f)
            blur_flags.append(bl_f)
            k += 1
        cap.release()

        if not frames:
            continue

        res_list = yolo.predict(frames, batch=32, imgsz=[384, 640], conf=0.14, verbose=False, device=device)
        trk = IoUTrackerFallback()
        kal = SkeletonKalmanPreprocessor()
        frame_offsets = [0]
        tids_flat, bbs_flat, kps_flat, cfs_flat = [], [], [], []

        for r0, t_s, ir_f, bl_f in zip(res_list, ts_list, dark_flags, blur_flags):
            high_c = enh.adaptive_det_conf(0.25, ir_f, bl_f)
            raw_d = []
            if r0.boxes is not None and r0.keypoints is not None and len(r0.boxes) > 0:
                bx = r0.boxes.xyxy.cpu().numpy()
                cf = r0.boxes.conf.cpu().numpy()
                kp = r0.keypoints.data.cpu().numpy()
                for j in range(len(bx)):
                    if kp[j].shape == (17, 3):
                        raw_d.append(((float(bx[j][0]), float(bx[j][1]), float(bx[j][2]), float(bx[j][3])), kp[j].astype(np.float32), float(cf[j])))
            tr_now = trk.update(raw_d, t_s, high_conf_thresh=high_c)
            for p in tr_now:
                sm_kp = kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=t_s)
                tids_flat.append(int(p.track_id))
                bbs_flat.append(np.array(p.bbox_xyxy, dtype=np.float32))
                kps_flat.append(sm_kp.astype(np.float32))
                cfs_flat.append(float(p.det_conf))
            frame_offsets.append(len(tids_flat))

        np.savez_compressed(
            str(out_dir / "{}_mt.npz".format(it["seq_id"])),
            timestamps=np.array(ts_list, dtype=np.float32),
            frame_offsets=np.array(frame_offsets, dtype=np.int32),
            track_ids=np.array(tids_flat, dtype=np.int32),
            bboxes=np.stack(bbs_flat, axis=0) if bbs_flat else np.zeros((0, 4), dtype=np.float32),
            keypoints=np.stack(kps_flat, axis=0) if kps_flat else np.zeros((0, 17, 3), dtype=np.float32),
            confs=np.array(cfs_flat, dtype=np.float32),
        )
        if idx_i % 25 == 0 or idx_i == len(todo):
            print("  Extracted GPU poses: {}/{}".format(idx_i, len(todo)))


def _extract_one_onnx_worker(args_tup: Tuple[str, str, str, str]) -> str:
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
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    ts_list = []
    frame_offsets = [0]
    tids_flat, bbs_flat, kps_flat, cfs_flat = [], [], [], []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        t_s = idx / max(fps, 1.0)
        ts_list.append(t_s)
        _, ir_f, bl_f, _, _ = enh.process_periodic(fr, 15)
        tracker.set_det_conf(enh.adaptive_det_conf(0.25, ir_f, bl_f))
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


def extract_onnx_multitrack_sequences(items: List[Dict], out_dir: Path, onnx_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for it in items:
        out_p = out_dir / "{}_onnx12_mt.npz".format(it["seq_id"])
        if not (out_p.exists() and out_p.stat().st_size > 1000):
            jobs.append((it["seq_id"], str(WS_ROOT / "data" / it["video_rel"]), str(out_p), str(onnx_path)))
    if not jobs:
        print("[CACHE] All {} ONNX Opset-12 Blind Test sequences already exist.".format(len(items)))
        return
    print("Extracting Pure ONNX Opset-12 Standalone poses for {} Blind Test clips (4 workers)...".format(len(jobs)))
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_extract_one_onnx_worker, jb) for jb in jobs]
        done_n = 0
        for f in as_completed(futs):
            _ = f.result()
            done_n += 1
            if done_n % 10 == 0 or done_n == len(jobs):
                print("  Extracted ONNX Blind Test poses: {}/{}".format(done_n, len(jobs)))


def _load_primary_track_from_mt(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(str(npz_path))
    ts = d["timestamps"]
    offs = d["frame_offsets"]
    bbs_all = d["bboxes"]
    kps_all = d["keypoints"]
    cfs_all = d["confs"]
    n = len(ts)
    bbs = np.zeros((n, 4), dtype=np.float32)
    kps = np.zeros((n, 17, 3), dtype=np.float32)
    cfs = np.zeros(n, dtype=np.float32)
    for i in range(n):
        s_i, e_i = int(offs[i]), int(offs[i + 1])
        if e_i > s_i:
            best_j = s_i
            best_sc = -1.0
            for j in range(s_i, e_i):
                sc = float(cfs_all[j]) * max(1.0, (bbs_all[j, 2] - bbs_all[j, 0]) * (bbs_all[j, 3] - bbs_all[j, 1]))
                if sc > best_sc:
                    best_sc = sc
                    best_j = j
            bbs[i] = bbs_all[best_j]
            kps[i] = kps_all[best_j]
            cfs[i] = cfs_all[best_j]
    return ts, bbs, kps, cfs


def _load_urfd_fall_starts() -> Dict[str, float]:
    out = {}  # type: Dict[str, float]
    p = WS_ROOT / "data" / "splits" / "urfall-cam0-falls.csv"
    by_seq = {}  # type: Dict[str, List[int]]
    with open(str(p), encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0].startswith("fall-"):
                by_seq.setdefault(row[0].strip(), []).append(int(float(row[2])))
    for sid, lbls in by_seq.items():
        # label == 0 means falling transition; label == 1 means lying on floor
        fall_idx = next((i for i, v in enumerate(lbls) if v >= 0), max(0, len(lbls) // 2))
        out[sid] = float(fall_idx) / 30.0
    return out


def _augment_seq(ts, bbs, kps, cfs, mode: str, width: float, rng: np.random.Generator):
    ts_o, bbs_o, kps_o, cf_o = ts.copy(), bbs.copy(), kps.copy(), cfs.copy()
    if mode == "mirror":
        valid = cf_o > 0.05
        bbs_o[valid, 0], bbs_o[valid, 2] = width - bbs[valid, 2], width - bbs[valid, 0]
        kp_m = kps_o[:, :, 2] > 0.05
        kps_o[:, :, 0] = np.where(kp_m, width - kps_o[:, :, 0], 0.0)
        for l_i, r_i in [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
            tmp = kps_o[:, l_i, :].copy()
            kps_o[:, l_i, :] = kps_o[:, r_i, :]
            kps_o[:, r_i, :] = tmp
    elif mode == "jitter":
        noise = rng.normal(0.0, 2.8, size=kps_o[:, :, :2].shape).astype(np.float32)
        kp_m = kps_o[:, :, 2] > 0.10
        kps_o[:, :, :2] = np.where(kp_m[:, :, None], kps_o[:, :, :2] + noise, 0.0)
        bbs_o[:, :4] += rng.normal(0.0, 2.2, size=bbs_o.shape).astype(np.float32)
        cf_o[rng.random(len(cf_o)) < 0.06] = 0.05
    return ts_o, bbs_o, kps_o, cf_o


def _build_temporal_labeled_windows(
    ts: np.ndarray,
    seq_ch: np.ndarray,
    is_fall: bool,
    fall_start_sec: float,
    scenario: str,
    step: int = 3,
) -> Tuple[List[np.ndarray], List[float], List[float]]:
    """
    Gắn nhãn chuẩn vật lý cho từng cửa sổ trượt nhân quả 75 frame (5.0s @ 15 Hz):
    - ADL: mọi cửa sổ = 0.0 (tăng trọng số 1.6x cho Hard Negatives: ngồi sàn, cúi, chống đẩy, nằm giường).
    - Fall: cửa sổ kết thúc TRƯỚC (t_fall_start + 0.25s) = 0.0 (vì lúc đó người đang đi/đứng/ăn bình thường!);
      chỉ cửa sổ kết thúc SAU (t_fall_start + 0.65s) mới = 1.0!
      (Nếu clip URFD ngắn chưa kéo dài tới +0.65s, lấy duy nhất cửa sổ cuối cùng làm 1.0).
    """
    n = len(seq_ch)
    if n < 5:
        return [], [], []

    end_indices = list(range(15, n, step))
    if not end_indices or end_indices[-1] != n - 1:
        end_indices.append(n - 1)

    is_hard_neg = any(k in scenario for k in ("floor", "pushup", "bend", "couch", "bed", "exercise", "crouch"))
    neg_w = 1.6 if is_hard_neg else 1.0

    X_out, y_out, w_out = [], [], []
    added_pos = False
    for ei in end_indices:
        t_end = float(ts[ei])
        if ei + 1 < SEQ_WIN_FRAMES:
            pad = np.repeat(seq_ch[:1], SEQ_WIN_FRAMES - (ei + 1), axis=0)
            win = np.vstack([pad, seq_ch[: ei + 1]])
        else:
            win = seq_ch[ei + 1 - SEQ_WIN_FRAMES : ei + 1]
        win_ct = np.transpose(win, (1, 0)).astype(np.float32)

        if not is_fall:
            X_out.append(win_ct)
            y_out.append(0.0)
            w_out.append(neg_w)
        else:
            if t_end < (fall_start_sec + 0.25):
                X_out.append(win_ct)
                y_out.append(0.0)
                w_out.append(1.0)
            elif t_end >= (fall_start_sec + 0.65):
                X_out.append(win_ct)
                y_out.append(1.0)
                w_out.append(1.0)
                added_pos = True

    if is_fall and (not added_pos):
        # Clip cắt cực ngắn ngay lúc chạm sàn (ví dụ URFD fall-21): lấy cửa sổ cuối cùng
        if n < SEQ_WIN_FRAMES:
            pad = np.repeat(seq_ch[:1], SEQ_WIN_FRAMES - n, axis=0)
            win = np.vstack([pad, seq_ch])
        else:
            win = seq_ch[n - SEQ_WIN_FRAMES : n]
        X_out.append(np.transpose(win, (1, 0)).astype(np.float32))
        y_out.append(1.0)
        w_out.append(1.0)

    return X_out, y_out, w_out


def retrain_calibrated_tcn(gmd_splits: Dict) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    urfd_splits = json.loads((WS_ROOT / "data" / "splits" / "urfd_real_splits.json").read_text(encoding="utf-8"))
    urfd_starts = _load_urfd_fall_starts()
    urfd_mt_dir = WS_ROOT / "data" / "pose_sequences" / "urfd_onnx12_multitrack"
    gmd_onnx_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_onnx12_multitrack"

    def _collect_split(split_name: str, augment: bool):
        X_all, y_all, w_all = [], [], []
        # 1. URFD (train / val / test)
        for it in urfd_splits[split_name]:
            sid = it["seq_id"]
            gt = bool(it["label"] == 1)
            sc = str(it.get("scenario", ""))
            f_start = urfd_starts.get(sid, 0.5) if gt else 0.0
            ts, bbs, kps, cfs = _load_primary_track_from_mt(urfd_mt_dir / "{}_mt_onnx12.npz".format(sid))
            variants = [("orig", (ts, bbs, kps, cfs))]
            if augment:
                variants.append(("mirror", _augment_seq(ts, bbs, kps, cfs, "mirror", 640.0, rng)))
                variants.append(("jitter", _augment_seq(ts, bbs, kps, cfs, "jitter", 640.0, rng)))
            for _, (tv, bv, kv, cv) in variants:
                ch = sequence_to_causal_channels(tv, bv, kv, cv)
                xw, yw, ww = _build_temporal_labeled_windows(tv, ch, gt, f_start, sc, step=3 if augment else 4)
                X_all.extend(xw)
                y_all.extend(yw)
                w_all.extend(ww)

        # 2. GMDCSA-24 (train=S1+S2, val=S3, test=S4 — 100% uniform Edge ONNX Opset-12 Multi-Track!)
        for it in gmd_splits[split_name]:
            sid = it["seq_id"]
            gt = bool(it["label"] == 1)
            sc = str(it.get("scenario", ""))
            f_start = float(it.get("fall_start_sec", 1.0)) if gt else 0.0
            npz_p = gmd_onnx_dir / "{}_onnx12_mt.npz".format(sid)
            ts, bbs, kps, cfs = _load_primary_track_from_mt(npz_p)
            variants = [("orig", (ts, bbs, kps, cfs))]
            if augment:
                variants.append(("mirror", _augment_seq(ts, bbs, kps, cfs, "mirror", 640.0, rng)))
                variants.append(("jitter", _augment_seq(ts, bbs, kps, cfs, "jitter", 640.0, rng)))
            for _, (tv, bv, kv, cv) in variants:
                ch = sequence_to_causal_channels(tv, bv, kv, cv)
                xw, yw, ww = _build_temporal_labeled_windows(tv, ch, gt, f_start, sc, step=3 if augment else 4)
                X_all.extend(xw)
                y_all.extend(yw)
                w_all.extend(ww)

        return (
            np.stack(X_all, axis=0).astype(np.float32),
            np.array(y_all, dtype=np.float32),
            np.array(w_all, dtype=np.float32),
        )

    X_tr, y_tr, w_tr = _collect_split("train", augment=True)
    X_va, y_va, _ = _collect_split("val", augment=False)
    X_te, y_te, _ = _collect_split("test", augment=False)

    print(
        "Window corpus (Zero Leakage): Train={} (pos={}, neg={}) | Val={} (pos={}, neg={}) | BlindTest={} (pos={}, neg={})".format(
            len(y_tr), int(np.sum(y_tr == 1)), int(np.sum(y_tr == 0)),
            len(y_va), int(np.sum(y_va == 1)), int(np.sum(y_va == 0)),
            len(y_te), int(np.sum(y_te == 1)), int(np.sum(y_te == 0)),
        )
    )

    # Strict Featurization Ordering: fit scaler ONLY on real Train windows!
    mean_tr = np.mean(X_tr, axis=(0, 2), keepdims=True).astype(np.float32)
    std_raw = np.std(X_tr, axis=(0, 2), keepdims=True).astype(np.float32)
    std_tr = np.where(std_raw > 1e-5, std_raw, 1.0).astype(np.float32)

    Xtr_t = torch.from_numpy((X_tr - mean_tr) / std_tr).to(device)
    ytr_t = torch.from_numpy(y_tr).to(device)
    wtr_t = torch.from_numpy(w_tr).to(device)
    Xva_t = torch.from_numpy((X_va - mean_tr) / std_tr).to(device)

    # Balanced class weight (moderate so probabilities stay well-calibrated, not pushed to 0.99 on negatives!)
    n_neg = float(np.sum(y_tr == 0))
    n_pos = max(1.0, float(np.sum(y_tr == 1)))
    pos_weight_val = min(2.2, max(1.0, 0.75 * (n_neg / n_pos)))
    ytr_smooth = ytr_t * 0.96 + 0.02  # mild label smoothing for clean calibration

    net = CausalFallTCN(in_ch=NUM_CHANNELS, hidden=32).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36, eta_min=1e-4)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    best_score = -1.0
    best_state = None
    best_th = 0.50

    for ep in range(36):
        net.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(Xtr_t), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            logits = net(Xtr_t[idx])
            raw_l = bce_none(logits, ytr_smooth[idx])
            cls_w = torch.where(ytr_t[idx] > 0.5, torch.full_like(raw_l, pos_weight_val), wtr_t[idx])
            loss = torch.mean(raw_l * cls_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(Xva_t)).cpu().numpy()

        # Evaluate calibration & F1 on Val (Unseen Room 3 + URFD Val)
        neg_p = p_va[y_va == 0]
        pos_p = p_va[y_va == 1]
        best_ep_f1 = 0.0
        best_ep_th = 0.50
        for th in np.linspace(0.35, 0.75, 17):
            pred = (p_va >= th).astype(np.int32)
            tp = int(np.sum((y_va == 1) & (pred == 1)))
            fp = int(np.sum((y_va == 0) & (pred == 1)))
            fn = int(np.sum((y_va == 1) & (pred == 0)))
            pr = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-9) if (pr + rc) > 0 else 0.0
            if f1 > best_ep_f1:
                best_ep_f1 = f1
                best_ep_th = float(th)

        # Penalize high false probabilities on ADL negatives (ensures clean HUD calibration!)
        adl_p90 = float(np.percentile(neg_p, 90)) if len(neg_p) else 0.0
        adl_med = float(np.median(neg_p)) if len(neg_p) else 0.0
        comp_score = best_ep_f1 - 0.15 * adl_p90 - 0.10 * adl_med
        if comp_score > best_score:
            best_score = comp_score
            best_th = best_ep_th
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    save_pt = WS_ROOT / "models" / "checkpoints" / "causal_fall_tcn_gen3.pt"
    save_npz = WS_ROOT / "models" / "checkpoints" / "causal_fall_tcn_gen5.npz"
    torch.save(
        {
            "state_dict": best_state,
            "mean": torch.from_numpy(mean_tr),
            "std": torch.from_numpy(std_tr),
            "threshold": best_th,
        },
        str(save_pt),
    )
    export_tcn_pt_to_npz(save_pt, save_npz)

    # Verify exact Pure-NumPy inference on Val & Blind Test!
    pred_np = OnlineCausalTCNPredictor(save_npz)

    def _eval_win_set(X_w, y_w, tag):
        probs = pred_np._infer_probs_np(X_w)
        yp = (probs >= best_th).astype(np.int32)
        tp = int(np.sum((y_w == 1) & (yp == 1)))
        tn = int(np.sum((y_w == 0) & (yp == 0)))
        fp = int(np.sum((y_w == 0) & (yp == 1)))
        fn = int(np.sum((y_w == 1) & (yp == 0)))
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9) if (pr + rc) > 0 else 0.0
        neg_probs = probs[y_w == 0]
        pos_probs = probs[y_w == 1]
        res = {
            "threshold": round(best_th, 3),
            "window_F1": round(f1, 4),
            "window_Precision": round(pr, 4),
            "window_Recall": round(rc, 4),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "ADL_prob_median": round(float(np.median(neg_probs)), 4),
            "ADL_prob_p90": round(float(np.percentile(neg_probs, 90)), 4),
            "Fall_prob_median": round(float(np.median(pos_probs)), 4),
            "Fall_prob_p25": round(float(np.percentile(pos_probs, 25)), 4),
        }
        print("  [{}] {}".format(tag, res))
        return res

    print("\n=== RETRAINED CAUSAL 1D-TCN (PURE-NUMPY {:.1f} KB) WINDOW METRICS ===".format(save_npz.stat().st_size / 1024.0))
    val_m = _eval_win_set(X_va, y_va, "Val (URFD Val + Room 3)")
    test_m = _eval_win_set(X_te, y_te, "Blind Test (URFD Test + Unseen Room 4 ONNX-12)")
    return {"val": val_m, "blind_test": test_m, "npz_kb": round(save_npz.stat().st_size / 1024.0, 2)}


def main() -> int:
    cfg = load_fall_ai_config()
    gmd_splits = download_full_gmdcsa24(WS_ROOT)
    extract_onnx_multitrack_sequences(
        gmd_splits["train"] + gmd_splits["val"] + gmd_splits["test"],
        WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_onnx12_multitrack",
        Path(cfg.model.pose_onnx_weights),
    )
    res = retrain_calibrated_tcn(gmd_splits)
    out_p = WS_ROOT / "experiments" / "results" / "tcn_retrain_calibration.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved TCN calibration summary to:", out_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
