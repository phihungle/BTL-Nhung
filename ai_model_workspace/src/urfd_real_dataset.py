#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tải và chuẩn hóa bộ dữ liệu Video RGB Người Thật UR Fall Detection Dataset (URFD - ĐH Rzeszów):
- 30 video ngã thật (fall-01 .. fall-30) + 40 video sinh hoạt hàng ngày thật (adl-01 .. adl-40).
- Tách sạch nửa khung hình Camera RGB thực (loại bỏ nửa ảnh Depth bên trái và vạch đen phân cách),
  nâng chuẩn Lanczos4 lên 640×480 @ 30.0 FPS.
- Tải kèm 2 file nhãn chuẩn từng khung hình (urfall-cam0-falls.csv, urfall-cam0-adls.csv)
  và chia cố định Stratified Train / Val / Test (chống rò rỉ dữ liệu 100%).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import ssl
import sys
from typing import Dict, List, Tuple
import urllib.request
import cv2
import numpy as np

URFD_BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data"


def _ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _download_bytes(url: str, retries: int = 3) -> bytes:
    ctx = _ssl_ctx()
    last_err = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Không tải được {url}: {last_err}")


def _fetch_and_extract_rgb(seq_id: str, raw_cache_dir: Path, rgb_out_dir: Path) -> Dict:
    mp4_name = f"{seq_id}-cam0.mp4"
    raw_path = raw_cache_dir / mp4_name
    rgb_path = rgb_out_dir / f"{seq_id}_rgb.mp4"

    if not rgb_path.exists() or rgb_path.stat().st_size < 10_000:
        if not raw_path.exists() or raw_path.stat().st_size < 10_000:
            data = _download_bytes(f"{URFD_BASE}/{mp4_name}")
            raw_path.write_bytes(data)
        cap = cv2.VideoCapture(str(raw_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        vw = cv2.VideoWriter(str(rgb_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
        n_frames = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            h, w = fr.shape[:2]
            # Nửa bên phải [322:w] là Camera RGB phòng thực (loại bỏ vạch đen giữa x=319..321)
            rgb_crop = fr[:, (w // 2 + 2) :] if w >= 600 else fr
            rgb_640 = cv2.resize(rgb_crop, (640, 480), interpolation=cv2.INTER_LANCZOS4)
            vw.write(rgb_640)
            n_frames += 1
        cap.release()
        vw.release()
        raw_path.unlink(missing_ok=True)
    else:
        cap = cv2.VideoCapture(str(rgb_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    return {
        "seq_id": seq_id,
        "video_rel": f"raw_videos/urfd_rgb/{seq_id}_rgb.mp4",
        "fps": round(fps, 2),
        "frames": n_frames,
        "duration_sec": round(n_frames / max(fps, 1.0), 2),
    }


def _parse_urfd_csv(csv_path: Path) -> Dict[str, List[int]]:
    seq_labels: Dict[str, List[int]] = {}
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            seq_name = row[0].strip()
            try:
                lbl = int(float(row[2].strip()))
            except ValueError:
                continue
            seq_labels.setdefault(seq_name, []).append(lbl)
    return seq_labels


def prepare_urfd_dataset(ws_root: Path) -> Dict:
    data_dir = ws_root / "data"
    raw_cache = data_dir / "raw_videos" / "urfd_raw_dual"
    rgb_dir = data_dir / "raw_videos" / "urfd_rgb"
    splits_dir = data_dir / "splits"
    raw_cache.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tải 2 file CSV nhãn gốc của URFD vào data/splits/
    for cname in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        cpath = splits_dir / cname
        if not cpath.exists() or cpath.stat().st_size < 1000:
            cpath.write_bytes(_download_bytes(f"{URFD_BASE}/{cname}"))

    fall_gt = _parse_urfd_csv(splits_dir / "urfall-cam0-falls.csv")
    adl_gt = _parse_urfd_csv(splits_dir / "urfall-cam0-adls.csv")

    seq_ids = [f"fall-{i:02d}" for i in range(1, 31)] + [f"adl-{i:02d}" for i in range(1, 41)]
    meta_map: Dict[str, Dict] = {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_and_extract_rgb, sid, raw_cache, rgb_dir): sid for sid in seq_ids}
        for fut in as_completed(futs):
            info = fut.result()
            meta_map[info["seq_id"]] = info

    # 2. Gán nhãn kịch bản chi tiết (Slice) dựa trên hồ sơ chuẩn URFD + frame-level CSV
    items: List[Dict] = []
    for sid in seq_ids:
        info = meta_map[sid]
        idx = int(sid.split("-")[1])
        if sid.startswith("fall-"):
            # Trong URFD: fall-01..20 đa số ngã từ tư thế đứng/đi, fall-21..30 ngã từ ghế ngồi
            slice_name = "real_fall_from_standing" if idx <= 20 else "real_fall_from_chair"
            gt_frames = fall_gt.get(sid, [])
            lying_frames = sum(1 for v in gt_frames if v == 1)
            label = 1
        else:
            gt_frames = adl_gt.get(sid, [])
            lying_frames = sum(1 for v in gt_frames if v == 1)
            label = 0
            # Trong URFD: các chuỗi ADL có frame posture == 1 là nằm nghỉ trên giường / sofa / sàn tập
            if lying_frames >= 15:
                slice_name = "real_adl_lying_bed_couch"
            elif idx <= 20:
                slice_name = "real_adl_sit_walk_daily"
            else:
                slice_name = "real_adl_crouch_bend_pickup"

        entry = {
            **info,
            "label": label,
            "scenario": slice_name,
            "urfd_lying_frames": lying_frames,
        }
        items.append(entry)

    # 3. Chia Stratified Train (~40%) / Val (~20%) / Test (~40%) cố định theo từng kịch bản
    by_slice: Dict[str, List[Dict]] = {}
    for it in items:
        by_slice.setdefault(it["scenario"], []).append(it)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for sc, group in sorted(by_slice.items()):
        group_sorted = sorted(group, key=lambda x: x["seq_id"])
        n = len(group_sorted)
        n_train = max(1, int(round(0.40 * n)))
        n_val = max(1, int(round(0.20 * n)))
        splits["train"].extend(group_sorted[:n_train])
        splits["val"].extend(group_sorted[n_train : n_train + n_val])
        splits["test"].extend(group_sorted[n_train + n_val :])

    out_json = splits_dir / "urfd_real_splits.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    return splits


if __name__ == "__main__":
    ws = Path(__file__).resolve().parent.parent
    sp = prepare_urfd_dataset(ws)
    for k, v in sp.items():
        pos = sum(x["label"] for x in v)
        neg = len(v) - pos
        print(f"Split {k:5s}: total={len(v):2d} (Fall={pos:2d}, ADL={neg:2d})")
