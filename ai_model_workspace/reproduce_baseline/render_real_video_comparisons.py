#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xuất video so sánh 2x2 (1280x720) trên các clip URFD và GMDCSA-24:
- Trên-trái: G01 YOLOv8n-Pose + ByteTrack (ONNX Opset-12)
- Trên-phải: G03 Varuni08 (|shoulder_y - hip_y| < 40 px)
- Dưới-trái: G02 AwaisShah75 (FallStateMachine inactivity_sec=1.5s)
- Dưới-phải: Pipeline nhóm (OnlineUnifiedFallEngine: FSM + NumPy 1D-TCN + Bed ROI)
"""

import importlib.util
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.fall_fsm import PostureState, resolve_bed_polygons_px
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import TrackedPerson

EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

URFD_COUCH_BED_ROI = (
    ((0.67, 0.68), (0.99, 0.68), (0.99, 0.99), (0.67, 0.99)),
)


def _load_g02_module():
    p = WS_ROOT / "reproduce_baseline" / "repos" / "G02_AwaisShah75" / "fall_detection_all_in_one.py"
    spec = importlib.util.spec_from_file_location("g02_awais_quad", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _g03_varuni_is_fallen(kp: np.ndarray) -> bool:
    """Công thức nguyên bản dòng 26-46 trong G03_Varuni08/fall_detector.py (không gọi YOLO top-level)."""
    sy = 0.5 * float(kp[5, 1] + kp[6, 1])
    hy = 0.5 * float(kp[11, 1] + kp[12, 1])
    ay = 0.5 * float(kp[15, 1] + kp[16, 1])
    v_span = abs(ay - sy)
    h_span = abs(float(kp[5, 0] - kp[6, 0]))
    return bool(v_span < h_span * 1.2 or abs(sy - hy) < 40.0)


def _draw_panel(
    base_bgr: np.ndarray,
    people: List[TrackedPerson],
    title: str,
    status_txt: str,
    header_mode: str,
    accent_bgr: Tuple[int, int, int],
    bed_polys_norm: Tuple[Tuple[Tuple[float, float], ...], ...] = (),
) -> np.ndarray:
    panel = cv2.resize(base_bgr, (640, 360))
    sx, sy = 640.0 / max(base_bgr.shape[1], 1), 360.0 / max(base_bgr.shape[0], 1)

    if bed_polys_norm:
        polys_px = resolve_bed_polygons_px(bed_polys_norm, (640, 360))
        overlay = panel.copy()
        for poly in polys_px:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], (220, 200, 0))
            cv2.polylines(panel, [pts], True, (255, 225, 0), 2)
        panel = cv2.addWeighted(overlay, 0.16, panel, 0.84, 0.0)
        if polys_px:
            px0 = int(min(pt[0] for pt in polys_px[0]))
            py0 = int(min(pt[1] for pt in polys_px[0]))
            cv2.putText(panel, "Smart Bed ROI", (max(6, px0 + 4), max(52, py0 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 235, 80), 1)

    is_alarm = header_mode == "alarm"
    for p in people:
        bb = p.bbox_xyxy
        kp = p.keypoints_xyc
        if p.det_conf >= 0.16 and (bb[2] - bb[0]) > 2.0:
            x1, y1, x2, y2 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
            box_col = (20, 20, 240) if is_alarm else accent_bgr
            cv2.rectangle(panel, (x1, y1), (x2, y2), box_col, 2)
            for i, j in EDGES:
                if kp[i, 2] >= 0.25 and kp[j, 2] >= 0.25:
                    p1 = (int(kp[i, 0] * sx), int(kp[i, 1] * sy))
                    p2 = (int(kp[j, 0] * sx), int(kp[j, 1] * sy))
                    cv2.line(panel, p1, p2, (255, 225, 0), 2)
            cv2.putText(
                panel,
                "ID:{} ({:.2f})".format(max(1, p.track_id), p.det_conf),
                (x1, max(48, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                box_col,
                2,
            )

    if header_mode == "alarm":
        hdr_bg = (20, 20, 200)
    elif header_mode == "warn":
        hdr_bg = (0, 125, 215)
    elif header_mode == "bed":
        hdr_bg = (130, 110, 20)
    else:
        hdr_bg = (30, 42, 58)
    cv2.rectangle(panel, (0, 0), (640, 34), hdr_bg, -1)
    cv2.putText(panel, "{} | {}".format(title, status_txt), (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
    return panel


def render_quad_video(
    seq_id: str,
    dataset_kind: str,
    out_mp4: Path,
    g02_mod,
    bed_polys_norm: Tuple[Tuple[Tuple[float, float], ...], ...] = (),
    t_lie_sec: float = 2.0,
) -> Tuple[np.ndarray, Dict]:
    cfg = load_fall_ai_config()
    cfg_eval = clone_cfg(
        cfg,
        kinematics=clone_cfg(cfg.kinematics, bed_exclusion_polygons=bed_polys_norm, t_lie_sec=t_lie_sec),
    )

    if dataset_kind == "urfd":
        vpath = WS_ROOT / "data" / "raw_videos" / "urfd_rgb" / "{}_rgb.mp4".format(seq_id)
        npz_path = WS_ROOT / "data" / "pose_sequences" / "urfd_onnx12_multitrack" / "{}_mt_onnx12.npz".format(seq_id)
        frame_size = (640, 480)
    else:
        vpath = WS_ROOT / "data" / "raw_videos" / "gmdcsa24_16_9" / "{}.mp4".format(seq_id)
        npz_path = WS_ROOT / "data" / "pose_sequences" / "gmdcsa24_subj4_onnx12_mt" / "{}_onnx12_mt.npz".format(seq_id)
        frame_size = (640, 360)

    d = np.load(str(npz_path))
    ts = d["timestamps"]
    offs = d["frame_offsets"]
    tids = d["track_ids"]
    bbs = d["bboxes"]
    kps = d["keypoints"]
    confs = d["confs"]

    occ_g02 = g02_mod.OcclusionEngine(conf_threshold=0.25)
    kin_g02 = g02_mod.KinematicExtractor(fps=15.0)
    fsm_g02 = g02_mod.FallStateMachine(fps=15.0)
    tracklet_g02 = None

    engine_ours = OnlineUnifiedFallEngine(cfg_eval)

    cap = cv2.VideoCapture(str(vpath))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = 2 if (dataset_kind == "urfd" and src_fps >= 24.0) else 1

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))

    g03_latched = False
    g02_latched = False
    ours_live_confirmed = False
    max_p_disp = 0.0
    max_lie_s = 0.0
    snapshot_quad = None  # type: Optional[np.ndarray]
    snap_idx = max(0, int(0.86 * len(ts)))

    raw_i = 0
    step_i = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if raw_i % stride != 0:
            raw_i += 1
            continue
        raw_i += 1
        if step_i >= len(ts):
            break

        t_sec = float(ts[step_i])
        s_i, e_i = int(offs[step_i]), int(offs[step_i + 1])
        people_now = [
            TrackedPerson(
                int(tids[j]),
                (float(bbs[j, 0]), float(bbs[j, 1]), float(bbs[j, 2]), float(bbs[j, 3])),
                kps[j],
                float(confs[j]),
                t_sec,
            )
            for j in range(s_i, e_i)
            if float(confs[j]) >= 0.16 and (float(bbs[j, 2]) - float(bbs[j, 0])) > 2.0
        ]
        # Primary person for single-track baselines G03 & G02
        primary = max(people_now, key=lambda x: x.det_conf) if people_now else None

        # 1. G01: YOLOv8n-Pose ONNX Opset-12 + ByteTrack raw
        p_g01 = _draw_panel(
            fr,
            people_now,
            "G01: YOLOv8n-Pose+ByteTrack",
            "t={:4.1f}s (17-KP Raw)".format(t_sec),
            "normal",
            (0, 200, 90),
        )

        # 2. G03: Varuni08 original
        if primary is not None and primary.det_conf >= 0.20 and _g03_varuni_is_fallen(primary.keypoints_xyc):
            g03_latched = True
        p_g03 = _draw_panel(
            fr,
            people_now,
            "G03: Varuni08 (Original)",
            "FALL ALERT! (|dy|<40px)" if g03_latched else "Normal",
            "alarm" if g03_latched else "normal",
            (0, 190, 255),
        )

        # 3. G02: AwaisShah75 original
        if primary is not None and primary.det_conf >= 0.20:
            bb_list = list(primary.bbox_xyxy)
            raw_kp = primary.keypoints_xyc.astype(np.float32)
            if tracklet_g02 is None:
                tracklet_g02 = g02_mod.Tracklet(1, bb_list, raw_kp)
            else:
                imp_kp, _, occ_stats = occ_g02.process_keypoints(raw_kp, tracklet_g02.imputed_kps_history, bb_list)
                tracklet_g02.update(bb_list, raw_kp, imp_kp)
                feats_g02 = kin_g02.extract_features(tracklet_g02.imputed_kps_history, tracklet_g02.bbox_history, occ_stats)
                st_g02, _ = fsm_g02.step(tracklet_g02, feats_g02, occ_stats)
                if st_g02 == fsm_g02.STATE_CONFIRMED_FALL:
                    g02_latched = True
        p_g02 = _draw_panel(
            fr,
            people_now,
            "G02: AwaisShah75 (Original)",
            "FALL CONFIRMED" if g02_latched else "Monitoring",
            "alarm" if g02_latched else "normal",
            (255, 160, 40),
        )

        # 4. Ours: Final Streaming OnlineUnifiedFallEngine (FSM + Pure-NumPy 1D-TCN + Smart Bed ROI)
        dec, probs = engine_ours.step_frame(people_now, t_sec, frame_size=frame_size)
        p_disp = max(probs.values()) if probs else 0.0
        max_p_disp = max(max_p_disp, p_disp)

        if dec.cmd_byte == cfg_eval.spi.cmd_fall_confirmed:
            ours_live_confirmed = True

        in_bed_now = any(pk.in_bed_roi for pk in dec.persons.values())
        lying_now = [pk.lying_elapsed_sec for pk in dec.persons.values() if pk.state == PostureState.LYING_VERIFY]
        cur_lie = max(lying_now) if lying_now else 0.0
        max_lie_s = max(max_lie_s, cur_lie)

        if len(dec.active_fallen_ids) > 0:
            ours_mode = "alarm"
            ours_txt = "FALL_CONFIRMED | p={:.2f}".format(p_disp)
        elif lying_now:
            ours_mode = "warn"
            ours_txt = "LYING {:.1f}/{:.1f}s | p={:.2f}".format(cur_lie, t_lie_sec, p_disp)
        elif in_bed_now:
            ours_mode = "bed"
            ours_txt = "BED ROI SAFE | p={:.2f}".format(p_disp)
        else:
            ours_mode = "normal"
            ours_txt = "MONITORING | p={:.2f}".format(p_disp)

        p_ours = _draw_panel(
            fr,
            people_now,
            "Ours: Edge FSM+TCN",
            ours_txt,
            ours_mode,
            (40, 210, 80),
            bed_polys_norm=bed_polys_norm,
        )

        quad = np.vstack([np.hstack([p_g01, p_g03]), np.hstack([p_g02, p_ours])])
        vw.write(quad)

        if ours_live_confirmed and snapshot_quad is None and len(dec.active_fallen_ids) > 0:
            snapshot_quad = quad.copy()
        elif step_i >= snap_idx and snapshot_quad is None and people_now:
            snapshot_quad = quad.copy()
        elif step_i == len(ts) - 1 and snapshot_quad is None:
            snapshot_quad = quad.copy()

        step_i += 1

    cap.release()
    vw.release()
    ours_eof_confirmed = ours_live_confirmed or (
        dataset_kind == "urfd" and len(ts) > 0 and engine_ours.fsm.has_unrecovered_impact_at_eof(float(ts[-1]))
    )
    assert snapshot_quad is not None
    return snapshot_quad, {
        "G03_Varuni": g03_latched,
        "G02_Awais": g02_latched,
        "Ours_Live_Confirmed": ours_live_confirmed,
        "Ours_EOF_Eval": ours_eof_confirmed,
        "Ours_Max_TCN_p": round(max_p_disp, 3),
        "Ours_Max_Lie_s": round(max_lie_s, 2),
    }


def main() -> int:
    g02_mod = _load_g02_module()
    vid_dir = WS_ROOT / "reproduce_baseline" / "outputs" / "videos"

    cases = [
        (
            "fall-02",
            "urfd",
            URFD_COUCH_BED_ROI,
            2.0,
            "Kịch bản 1 — Ngã Thật Từ Tư Thế Đứng (URFD fall-02 | Nhãn thật = FALL)",
        ),
        (
            "adl-10",
            "urfd",
            URFD_COUCH_BED_ROI,
            2.0,
            "Kịch bản 2 — Đi Lại & Nằm Nghỉ Trên Sofa (URFD adl-10 | Smart Bed ROI | Nhãn thật = NORMAL)",
        ),
        (
            "adl-35",
            "urfd",
            URFD_COUCH_BED_ROI,
            2.0,
            "Kịch bản 3 — Nằm Nghỉ Tập Test Mù Trên Sofa (URFD adl-35 | Smart Bed ROI | Nhãn thật = NORMAL)",
        ),
        (
            "gmd_s4_fall_03",
            "gmdcsa24",
            (),
            2.1,
            "Kịch bản 4 — Ngã Thật Phòng Ngủ 16:9 Mới Hoàn Toàn (GMDCSA-24 Room 4 | ONNX-12 Live T_LIE=2.1s)",
        ),
    ]

    snaps = []
    for sid, ds_kind, bed_roi, t_lie, desc in cases:
        mp4_out = vid_dir / "quad_compare_{}.mp4".format(sid)
        snap, trig = render_quad_video(sid, ds_kind, mp4_out, g02_mod, bed_polys_norm=bed_roi, t_lie_sec=t_lie)
        snaps.append((desc, snap))
        print("Rendered {}: {}".format(mp4_out.name, trig))

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 24.0), dpi=300)
    for ax, (desc, snap_bgr) in zip(axes, snaps):
        ax.imshow(cv2.cvtColor(snap_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(desc, fontsize=11.5, fontweight="bold", pad=8)
        ax.axis("off")
    plt.suptitle(
        "Đối Chứng Thực Nghiệm 4 Phương Pháp Trên Video Người Thật (URFD & GMDCSA-24 16:9 — Streaming OnlineUnifiedFallEngine)",
        fontsize=12.8,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout()
    out_png = WS_ROOT / "reproduce_baseline" / "outputs" / "real_video_4way_comparison.png"
    fig.savefig(str(out_png), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved 4-way comparison montage:", out_png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
