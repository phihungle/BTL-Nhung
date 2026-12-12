#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm tra toàn vẹn video, sửa lỗi đọc nhãn thời gian CSV, trích xuất pose ONNX Opset-12
(219 clip) và lưu bảng kiểm kê SHA-256 tránh trùng lặp giữa Train/Val/Test.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Dict, List, Set, Tuple
import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import load_fall_ai_config
from src.pose_tracker import PoseTrackerEngine
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor

REQUIRED_NPZ_KEYS = ("timestamps", "frame_offsets", "track_ids", "bboxes", "keypoints", "confs")


def sha256_16(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(str(file_path), "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def probe_video_meta(vid_path: Path) -> Dict:
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video: {}".format(vid_path))
    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError("Cannot decode first frame: {}".format(vid_path))
    h_px, w_px = int(first_frame.shape[0]), int(first_frame.shape[1])
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_frames <= 0:
        n_frames = 1
        while True:
            ok_n, _ = cap.read()
            if not ok_n:
                break
            n_frames += 1
    cap.release()
    ar_tag = "16:9" if abs((float(w_px) / max(float(h_px), 1.0)) - (16.0 / 9.0)) < 0.08 else (
        "4:3" if abs((float(w_px) / max(float(h_px), 1.0)) - (4.0 / 3.0)) < 0.08 else "{}:{}".format(w_px, h_px)
    )
    return {
        "width": w_px,
        "height": h_px,
        "aspect_ratio": ar_tag,
        "fps": round(fps, 3),
        "frames": int(n_frames),
        "duration_sec": round(float(n_frames) / max(fps, 1.0), 2),
        "sha256_16": sha256_16(vid_path),
    }


def parse_fall_interval_fixed(cls_str: str, vid_dur_sec: float = 0.0) -> Tuple[float, float]:
    """Vá dứt điểm 3 lỗi phân tích nhãn GMDCSA-24: nhiều đoạn Falling, viết tắt 'Fall', và thiếu ngoặc [a to b]."""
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


def _extract_one_gmd_onnx12_mt(args_tup: Tuple[str, str, str, str]) -> str:
    sid, vid_path_str, out_npz_str, onnx_path_str = args_tup
    out_p = Path(out_npz_str)
    if out_p.exists() and out_p.stat().st_size > 800:
        return sid

    try:
        cv2.setNumThreads(2)
    except Exception:
        pass

    tracker = PoseTrackerEngine(onnx_path_str, det_conf_thresh=0.24, prefer_edge_runtime=True)
    enh = AdaptiveNightIREnhancer()
    kal = SkeletonKalmanPreprocessor()

    cap = cv2.VideoCapture(vid_path_str)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)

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
        if fr.shape[1] != 640 or fr.shape[0] != 360:
            fr = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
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


def repair_splits_and_extract_onnx12(max_workers: int = 6) -> None:
    cfg = load_fall_ai_config()
    urfd_p = WS_ROOT / "data" / "splits" / "urfd_real_splits.json"
    gmd_p = WS_ROOT / "data" / "splits" / "gmdcsa24_full_splits.json"

    urfd = json.loads(urfd_p.read_text(encoding="utf-8"))
    for split_k in ("train", "val", "test"):
        for it in urfd[split_k]:
            vp = WS_ROOT / "data" / it["video_rel"]
            meta = probe_video_meta(vp)
            it.update(meta)
    urfd_p.write_text(json.dumps(urfd, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[REPAIR] Enriched urfd_real_splits.json (70 videos with verified resolution/FPS/SHA-256).")

    gmd = json.loads(gmd_p.read_text(encoding="utf-8"))
    fixed_annots = []  # type: List[str]
    for split_k in ("train", "val", "test"):
        for it in gmd[split_k]:
            vp = WS_ROOT / "data" / it["video_rel"]
            meta = probe_video_meta(vp)
            it.update(meta)
            if int(it["label"]) == 1:
                old_tup = (it.get("fall_start_sec"), it.get("fall_end_sec"), it.get("fall_span_sec"))
                t1, t2 = parse_fall_interval_fixed(str(it.get("classes_raw", "")), float(meta["duration_sec"]))
                span = round(max(0.0, t2 - t1), 2)
                it["fall_start_sec"] = t1
                it["fall_end_sec"] = t2
                it["fall_span_sec"] = span
                if (t1, t2, span) != old_tup:
                    fixed_annots.append("{}: {} -> ({}, {}, {})".format(it["seq_id"], old_tup, t1, t2, span))

    for it in gmd.get("bed_only_excluded", []):
        t1, t2 = parse_fall_interval_fixed(str(it.get("classes_raw", "")), 0.0)
        it["fall_start_sec"] = t1
        it["fall_end_sec"] = t2
        it["fall_span_sec"] = round(max(0.0, t2 - t1), 2)

    gmd["counts"] = {
        "train_total": len(gmd["train"]),
        "train_fall": sum(1 for x in gmd["train"] if int(x["label"]) == 1),
        "train_adl": sum(1 for x in gmd["train"] if int(x["label"]) == 0),
        "train_dark": sum(1 for x in gmd["train"] if bool(x.get("is_dark"))),
        "val_total": len(gmd["val"]),
        "val_fall": sum(1 for x in gmd["val"] if int(x["label"]) == 1),
        "val_adl": sum(1 for x in gmd["val"] if int(x["label"]) == 0),
        "val_dark": sum(1 for x in gmd["val"] if bool(x.get("is_dark"))),
        "test_total": len(gmd["test"]),
        "test_fall": sum(1 for x in gmd["test"] if int(x["label"]) == 1),
        "test_adl": sum(1 for x in gmd["test"] if int(x["label"]) == 0),
        "test_dark": sum(1 for x in gmd["test"] if bool(x.get("is_dark"))),
        "total_active": len(gmd["train"]) + len(gmd["val"]) + len(gmd["test"]),
        "total_dark": sum(1 for k in ("train", "val", "test") for x in gmd[k] if bool(x.get("is_dark"))),
        "bed_only_falls_excluded": len(gmd.get("bed_only_excluded", [])),
    }
    gmd_p.write_text(json.dumps(gmd, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[REPAIR] Enriched gmdcsa24_full_splits.json (149 videos, {} temporal annotations fixed):".format(len(fixed_annots)))
    for fa in fixed_annots:
        print("  -", fa)

    # Build unified 149/149 ONNX Opset-12 Multi-Track pose cache
    out_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_onnx12_multitrack"
    s4_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_subj4_onnx12_mt"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = str(cfg.model.pose_onnx_weights)

    copied = 0
    jobs = []  # type: List[Tuple[str, str, str, str]]
    all_gmd = gmd["train"] + gmd["val"] + gmd["test"]
    for it in all_gmd:
        sid = it["seq_id"]
        dst_p = out_dir / "{}_onnx12_mt.npz".format(sid)
        if dst_p.exists() and dst_p.stat().st_size > 800:
            continue
        src_s4 = s4_dir / "{}_onnx12_mt.npz".format(sid)
        if src_s4.exists() and src_s4.stat().st_size > 800:
            shutil.copy2(str(src_s4), str(dst_p))
            copied += 1
            continue
        jobs.append((sid, str(WS_ROOT / "data" / it["video_rel"]), str(dst_p), onnx_path))

    print("[ONNX-12] Reused {} cached Subject 4 files; extracting {} remaining clips ({} workers)...".format(copied, len(jobs), max_workers))
    if jobs:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_extract_one_gmd_onnx12_mt, jb) for jb in jobs]
            done_c = 0
            for f in as_completed(futs):
                _ = f.result()
                done_c += 1
                if done_c % 20 == 0 or done_c == len(jobs):
                    print("  Extracted {}/{} clips ({:.1f}s)".format(done_c, len(jobs), time.time() - t0))


def _check_npz_valid(npz_path: Path) -> Tuple[bool, str]:
    if not npz_path.exists() or npz_path.stat().st_size <= 500:
        return (False, "missing or empty")
    try:
        d = np.load(str(npz_path))
        for k in REQUIRED_NPZ_KEYS:
            if k not in d:
                return (False, "missing key {}".format(k))
        n_ts = len(d["timestamps"])
        n_off = len(d["frame_offsets"])
        if n_ts < 10 or n_off != n_ts + 1:
            return (False, "bad lengths ts={} off={}".format(n_ts, n_off))
        return (True, "ok")
    except Exception as exc:
        return (False, str(exc))


def verify_and_freeze() -> Dict:
    urfd_p = WS_ROOT / "data" / "splits" / "urfd_real_splits.json"
    gmd_p = WS_ROOT / "data" / "splits" / "gmdcsa24_full_splits.json"
    urfd = json.loads(urfd_p.read_text(encoding="utf-8"))
    gmd = json.loads(gmd_p.read_text(encoding="utf-8"))

    errors = []  # type: List[str]

    # 1. Verify URFD (70 videos)
    u_ids = {}  # type: Dict[str, Set[str]]
    u_hashes = {}  # type: Dict[str, Set[str]]
    u_durs = []  # type: List[float]
    u_onnx_ok = 0
    u_onnx_dir = WS_ROOT / "data" / "pose_sequences" / "urfd_onnx12_multitrack"
    for split_k in ("train", "val", "test"):
        u_ids[split_k] = set()
        u_hashes[split_k] = set()
        for it in urfd[split_k]:
            sid = it["seq_id"]
            vp = WS_ROOT / "data" / it["video_rel"]
            if not vp.exists():
                errors.append("URFD missing video: {}".format(vp))
                continue
            meta = probe_video_meta(vp)
            if (meta["width"], meta["height"]) != (640, 480):
                errors.append("URFD bad resolution {}: {}x{}".format(sid, meta["width"], meta["height"]))
            if meta["frames"] < 15:
                errors.append("URFD short frames {}: {}".format(sid, meta["frames"]))
            if it.get("sha256_16") and it["sha256_16"] != meta["sha256_16"]:
                errors.append("URFD SHA mismatch {}".format(sid))
            u_ids[split_k].add(sid)
            u_hashes[split_k].add(meta["sha256_16"])
            u_durs.append(meta["duration_sec"])
            ok_npz, msg_npz = _check_npz_valid(u_onnx_dir / "{}_mt_onnx12.npz".format(sid))
            if ok_npz:
                u_onnx_ok += 1
            else:
                errors.append("URFD ONNX-12 npz {} -> {}".format(sid, msg_npz))

    u_id_overlap = len((u_ids["train"] & u_ids["val"]) | (u_ids["train"] & u_ids["test"]) | (u_ids["val"] & u_ids["test"]))
    u_hash_overlap = len((u_hashes["train"] & u_hashes["val"]) | (u_hashes["train"] & u_hashes["test"]) | (u_hashes["val"] & u_hashes["test"]))
    if u_id_overlap > 0 or u_hash_overlap > 0:
        errors.append("URFD leakage detected: id_overlap={}, hash_overlap={}".format(u_id_overlap, u_hash_overlap))

    # 2. Verify GMDCSA-24 (149 videos)
    g_ids = {}  # type: Dict[str, Set[str]]
    g_hashes = {}  # type: Dict[str, Set[str]]
    g_subjs = {}  # type: Dict[str, Set[int]]
    g_durs = []  # type: List[float]
    g_slices = {}  # type: Dict[str, int]
    g_onnx_ok = 0
    g_zero_span_falls = 0
    g_onnx_dir = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_onnx12_multitrack"
    for split_k in ("train", "val", "test"):
        g_ids[split_k] = set()
        g_hashes[split_k] = set()
        g_subjs[split_k] = set()
        for it in gmd[split_k]:
            sid = it["seq_id"]
            vp = WS_ROOT / "data" / it["video_rel"]
            if not vp.exists():
                errors.append("GMD missing video: {}".format(vp))
                continue
            meta = probe_video_meta(vp)
            if (meta["width"], meta["height"]) != (640, 360):
                errors.append("GMD bad resolution {}: {}x{}".format(sid, meta["width"], meta["height"]))
            if meta["frames"] < 15:
                errors.append("GMD short frames {}: {}".format(sid, meta["frames"]))
            if it.get("sha256_16") and it["sha256_16"] != meta["sha256_16"]:
                errors.append("GMD SHA mismatch {}".format(sid))
            g_ids[split_k].add(sid)
            g_hashes[split_k].add(meta["sha256_16"])
            g_subjs[split_k].add(int(it["subject"]))
            g_durs.append(meta["duration_sec"])
            sc = str(it.get("scenario", "unknown"))
            g_slices[sc] = g_slices.get(sc, 0) + 1
            if int(it["label"]) == 1:
                fs = float(it.get("fall_start_sec", 0.0))
                fe = float(it.get("fall_end_sec", 0.0))
                sp = float(it.get("fall_span_sec", 0.0))
                if sp < 0.45 or fs < 0.0 or fe <= fs or fe > (meta["duration_sec"] + 0.65):
                    g_zero_span_falls += 1
                    errors.append("GMD invalid fall interval {}: [{}, {}] span={} dur={}".format(sid, fs, fe, sp, meta["duration_sec"]))
            ok_npz, msg_npz = _check_npz_valid(g_onnx_dir / "{}_onnx12_mt.npz".format(sid))
            if ok_npz:
                g_onnx_ok += 1
            else:
                errors.append("GMD ONNX-12 npz {} -> {}".format(sid, msg_npz))

    g_id_overlap = len((g_ids["train"] & g_ids["val"]) | (g_ids["train"] & g_ids["test"]) | (g_ids["val"] & g_ids["test"]))
    g_hash_overlap = len((g_hashes["train"] & g_hashes["val"]) | (g_hashes["train"] & g_hashes["test"]) | (g_hashes["val"] & g_hashes["test"]))
    if g_id_overlap > 0 or g_hash_overlap > 0:
        errors.append("GMD leakage detected: id_overlap={}, hash_overlap={}".format(g_id_overlap, g_hash_overlap))
    if g_subjs["train"] != {1, 2} or g_subjs["val"] != {3} or g_subjs["test"] != {4}:
        errors.append("GMD subject split violation: {}".format(g_subjs))

    # 3. Verify optional 04_SPEC 16:9 System Acceptance Suite (non-train)
    spec_dir = WS_ROOT / "data" / "raw_videos" / "spec_acceptance_16_9"
    spec_manifest_p = spec_dir / "manifest.json"
    spec_summary = {"present": False, "total_clips": 0, "train_val_hash_overlap": 0}
    if spec_manifest_p.exists():
        spec_items = json.loads(spec_manifest_p.read_text(encoding="utf-8"))
        train_val_hashes = u_hashes["train"] | u_hashes["val"] | g_hashes["train"] | g_hashes["val"]
        spec_overlap = 0
        spec_hashes = []
        for sit in spec_items:
            svp = spec_dir / sit["filename"]
            if not svp.exists():
                errors.append("Spec suite missing clip: {}".format(svp))
                continue
            smeta = probe_video_meta(svp)
            if (smeta["width"], smeta["height"]) != (640, 360):
                errors.append("Spec suite bad resolution {}: {}x{}".format(sit["filename"], smeta["width"], smeta["height"]))
            if smeta["sha256_16"] in train_val_hashes:
                spec_overlap += 1
                errors.append("Spec suite hash overlaps Train/Val: {}".format(sit["filename"]))
            spec_hashes.append({"filename": sit["filename"], "sha256_16": smeta["sha256_16"], "duration_sec": smeta["duration_sec"]})
        spec_summary = {
            "present": True,
            "suite_type": "system_acceptance_16_9_non_train",
            "total_clips": len(spec_items),
            "fall_clips": sum(1 for x in spec_items if int(x["label"]) == 1),
            "adl_clips": sum(1 for x in spec_items if int(x["label"]) == 0),
            "expect_person_up_clips": sum(1 for x in spec_items if bool(x.get("expect_person_up"))),
            "train_val_hash_overlap": spec_overlap,
            "clips": spec_hashes,
        }

    total_bench = len(urfd["train"]) + len(urfd["val"]) + len(urfd["test"]) + len(gmd["train"]) + len(gmd["val"]) + len(gmd["test"])
    total_onnx = u_onnx_ok + g_onnx_ok

    manifest = {
        "freeze_version": "v1.0",
        "frozen_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "all_checks_passed": (len(errors) == 0) and (total_bench == 219) and (total_onnx == 219),
        "errors": errors,
        "public_benchmark_summary": {
            "total_videos": total_bench,
            "uniform_onnx12_pose_caches": total_onnx,
            "zero_leakage_verified": (u_id_overlap == 0 and u_hash_overlap == 0 and g_id_overlap == 0 and g_hash_overlap == 0),
            "invalid_fall_annotations": g_zero_span_falls,
        },
        "urfd": {
            "total": len(urfd["train"]) + len(urfd["val"]) + len(urfd["test"]),
            "resolution": "640x480 (4:3)",
            "splits": {k: len(urfd[k]) for k in ("train", "val", "test")},
            "onnx12_multitrack_caches": u_onnx_ok,
            "id_overlap": u_id_overlap,
            "sha256_overlap": u_hash_overlap,
            "duration_sec_min_med_max": [round(min(u_durs), 2), round(float(np.median(u_durs)), 2), round(max(u_durs), 2)] if u_durs else [],
        },
        "gmdcsa24": {
            "total": len(gmd["train"]) + len(gmd["val"]) + len(gmd["test"]),
            "resolution": "640x360 (16:9 @ 15 FPS)",
            "counts": gmd.get("counts", {}),
            "subject_splits": {k: sorted(list(v)) for k, v in g_subjs.items()},
            "onnx12_multitrack_caches": g_onnx_ok,
            "id_overlap": g_id_overlap,
            "sha256_overlap": g_hash_overlap,
            "invalid_fall_annotations": g_zero_span_falls,
            "scenario_slices": g_slices,
            "duration_sec_min_med_max": [round(min(g_durs), 2), round(float(np.median(g_durs)), 2), round(max(g_durs), 2)] if g_durs else [],
        },
        "spec_acceptance_16_9": spec_summary,
    }

    out_p = WS_ROOT / "data" / "splits" / "dataset_freeze_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== DATASET FREEZE & ZERO-LEAKAGE AUDIT ===")
    print("all_checks_passed :", manifest["all_checks_passed"])
    print("benchmark_videos  : {}/219 | uniform_onnx12_caches: {}/219".format(total_bench, total_onnx))
    print("spec_acceptance   : present={}, clips={}".format(spec_summary["present"], spec_summary["total_clips"]))
    if errors:
        print("ERRORS ({}):".format(len(errors)))
        for e in errors[:20]:
            print("  [ERR]", e)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify, repair annotations, extract uniform ONNX-12 poses & freeze dataset")
    ap.add_argument("--repair-and-extract", action="store_true", help="Fix annotations, compute SHA-256 & extract 149/149 GMDCSA-24 ONNX-12 caches")
    ap.add_argument("--verify", action="store_true", help="Verify dataset integrity & write dataset_freeze_manifest.json")
    ap.add_argument("--workers", type=int, default=6, help="Parallel CPU workers for ONNX-12 extraction")
    args = ap.parse_args()

    if args.repair_and_extract:
        repair_splits_and_extract_onnx12(max_workers=args.workers)
    manifest = verify_and_freeze()
    return 0 if manifest["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
