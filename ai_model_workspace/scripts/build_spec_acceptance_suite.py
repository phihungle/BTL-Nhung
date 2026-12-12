#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tạo bộ 10 video 16:9 (640x360 @ 15 FPS) tại data/raw_videos/spec_acceptance_16_9/ từ tập Subject 4
để kiểm tra các chức năng FR-01 (ngã), FR-02 (sinh hoạt), FR-03 (đứng dậy PERSON_UP và cảnh 2 người).
"""

import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List
import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
GMD_VID_DIR = WS_ROOT / "data" / "raw_videos" / "gmdcsa24_16_9"
S4_NPZ_DIR = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_subj4_onnx12_mt"
OUT_DIR = WS_ROOT / "data" / "raw_videos" / "spec_acceptance_16_9"


def _read_frames_640x360(vid_path: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open source video: {}".format(vid_path))
    frames = []  # type: List[np.ndarray]
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fr.shape[1] != 640 or fr.shape[0] != 360:
            fr = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
        frames.append(fr)
    cap.release()
    return frames


def _write_mp4_15fps(out_path: Path, frames: List[np.ndarray]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for fr in frames:
        vw.write(fr)
    vw.release()


def _median_person_cx(seq_id: str, default_cx: int = 240) -> int:
    npz_p = S4_NPZ_DIR / "{}_onnx12_mt.npz".format(seq_id)
    if not npz_p.exists():
        return default_cx
    d = np.load(str(npz_p))
    bbs, cfs = d["bboxes"], d["confs"]
    valid = cfs >= 0.25
    if not np.any(valid):
        return default_cx
    return int(np.median(0.5 * (bbs[valid, 0] + bbs[valid, 2])))


def _build_fall_then_standup(fall_sid: str, upright_sid: str, out_path: Path, upright_frames_n: int = 50) -> None:
    """Nối clip ngã thật Subject 4 (đã nằm đủ > 2.1s) với 3.3s clip đứng/đi bộ cùng diễn viên trong cùng phòng."""
    f_fall = _read_frames_640x360(GMD_VID_DIR / "{}.mp4".format(fall_sid))
    f_up = _read_frames_640x360(GMD_VID_DIR / "{}.mp4".format(upright_sid))
    tail_up = f_up[: min(len(f_up), upright_frames_n)]
    # Hòa mượt 5 khung chuyển cảnh để giữ tự nhiên trên khung hình 15 FPS
    n_blend = min(5, len(f_fall), len(tail_up))
    blended = []  # type: List[np.ndarray]
    for i in range(n_blend):
        alpha = float(i + 1) / float(n_blend + 1)
        blended.append(cv2.addWeighted(f_fall[-1], 1.0 - alpha, tail_up[0], alpha, 0.0))
    _write_mp4_15fps(out_path, f_fall + blended + tail_up)


def _build_2person_composite(
    left_sid: str,
    left_x0: int,
    left_w: int,
    right_sid: str,
    right_center_x: int,
    right_w: int,
    out_path: Path,
    total_frames: int = 105,
) -> None:
    """Ghép 2 người thật tỷ lệ 1:1 (không bóp méo ngang W/H) thành khung chuẩn 640×360 @ 15 FPS."""
    assert left_w + right_w == 640
    fa_all = _read_frames_640x360(GMD_VID_DIR / "{}.mp4".format(left_sid))
    fb_all = _read_frames_640x360(GMD_VID_DIR / "{}.mp4".format(right_sid))
    lx0 = max(0, min(640 - left_w, int(left_x0)))
    rx0 = max(0, min(640 - right_w, int(right_center_x - right_w // 2)))

    out_frames = []  # type: List[np.ndarray]
    n_tot = max(total_frames, len(fa_all))
    for i in range(n_tot):
        fa = fa_all[min(i, len(fa_all) - 1)][:, lx0 : lx0 + left_w]
        fb = fb_all[i % len(fb_all)][:, rx0 : rx0 + right_w]
        out_frames.append(np.hstack([fa, fb]))
    _write_mp4_15fps(out_path, out_frames)


def build_suite() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1..3: Single-person real floor falls (Daylight + Lights-Off)
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_fall_16.mp4"), str(OUT_DIR / "fall_01_daylight.mp4"))
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_fall_03.mp4"), str(OUT_DIR / "fall_02_lights_off.mp4"))
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_fall_07.mp4"), str(OUT_DIR / "fall_03_side_dark.mp4"))

    # 4..5: FR-03 Fall -> Self-Recovery Stand-Up (0x10 FALL_CONFIRMED then 0x11 PERSON_UP)
    _build_fall_then_standup("gmd_s4_fall_16", "gmd_s4_adl_19", OUT_DIR / "up_01_fall_then_standup_day.mp4", upright_frames_n=50)
    _build_fall_then_standup("gmd_s4_fall_03", "gmd_s4_adl_02", OUT_DIR / "up_02_fall_then_standup_dark.mp4", upright_frames_n=50)

    # 6..7: FR-03 Real-Pixel 2-Person Simultaneous (Victim + Caregiver & 2 Normal People)
    cx_adl01 = _median_person_cx("gmd_s4_adl_01", 226)
    cx_adl02 = _median_person_cx("gmd_s4_adl_02", 215)
    _build_2person_composite(
        "gmd_s4_fall_03", 0, 384,
        "gmd_s4_adl_01", cx_adl01, 256,
        OUT_DIR / "mp_fall_01_victim_and_caregiver.mp4",
        total_frames=100,
    )
    _build_2person_composite(
        "gmd_s4_adl_01", max(0, cx_adl01 - 160), 320,
        "gmd_s4_adl_02", cx_adl02, 320,
        OUT_DIR / "mp_adl_01_two_people_normal.mp4",
        total_frames=105,
    )

    # 8..10: FR-02 Hard Daily Activities (Sit/Desk dark, Bend/Pickup, Push-up dark)
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_adl_01.mp4"), str(OUT_DIR / "adl_01_sit_desk_dark.mp4"))
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_adl_17.mp4"), str(OUT_DIR / "adl_02_bend_pickup.mp4"))
    shutil.copy2(str(GMD_VID_DIR / "gmd_s4_adl_06.mp4"), str(OUT_DIR / "adl_03_pushup_dark.mp4"))

    manifest = [
        {"filename": "fall_01_daylight.mp4", "label": 1, "expect_person_up": False, "scenario": "fr01_fall_daylight", "source_clips": ["gmd_s4_fall_16"]},
        {"filename": "fall_02_lights_off.mp4", "label": 1, "expect_person_up": False, "scenario": "fr01_fall_lights_off", "source_clips": ["gmd_s4_fall_03"]},
        {"filename": "fall_03_side_dark.mp4", "label": 1, "expect_person_up": False, "scenario": "fr01_fall_side_dark", "source_clips": ["gmd_s4_fall_07"]},
        {"filename": "up_01_fall_then_standup_day.mp4", "label": 1, "expect_person_up": True, "scenario": "fr03_fall_then_standup_day", "source_clips": ["gmd_s4_fall_16", "gmd_s4_adl_19"]},
        {"filename": "up_02_fall_then_standup_dark.mp4", "label": 1, "expect_person_up": True, "scenario": "fr03_fall_then_standup_dark", "source_clips": ["gmd_s4_fall_03", "gmd_s4_adl_02"]},
        {"filename": "mp_fall_01_victim_and_caregiver.mp4", "label": 1, "expect_person_up": False, "scenario": "fr03_multiperson_fall_with_caregiver", "source_clips": ["gmd_s4_fall_03", "gmd_s4_adl_01"]},
        {"filename": "mp_adl_01_two_people_normal.mp4", "label": 0, "expect_person_up": False, "scenario": "fr02_multiperson_normal_adl", "source_clips": ["gmd_s4_adl_01", "gmd_s4_adl_02"]},
        {"filename": "adl_01_sit_desk_dark.mp4", "label": 0, "expect_person_up": False, "scenario": "fr02_adl_sit_desk_dark", "source_clips": ["gmd_s4_adl_01"]},
        {"filename": "adl_02_bend_pickup.mp4", "label": 0, "expect_person_up": False, "scenario": "fr02_adl_bend_pickup", "source_clips": ["gmd_s4_adl_17"]},
        {"filename": "adl_03_pushup_dark.mp4", "label": 0, "expect_person_up": False, "scenario": "fr02_adl_pushup_dark", "source_clips": ["gmd_s4_adl_06"]},
    ]  # type: List[Dict]

    manifest_p = OUT_DIR / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Built 10-clip 04_SPEC System Acceptance Suite in:", OUT_DIR)
    for m in manifest:
        sz_kb = (OUT_DIR / m["filename"]).stat().st_size / 1024.0
        print("  - {:36s} | lbl={} | up={} | {:6.1f} KB".format(m["filename"], m["label"], int(m["expect_person_up"]), sz_kb))
    return OUT_DIR


if __name__ == "__main__":
    build_suite()
    sys.exit(0)
