#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ phân loại kết hợp đặc trưng sinh cơ học theo cửa sổ trượt (6.0s) và hồi quy L2
có ràng buộc dấu trọng số; tương thích Python 3.6.9+ trên Jetson Nano.
"""

from collections import deque
import json
import math
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .config_loader import FallAIConfig
from .fall_fsm import PersonKinematics, PostureState, SpatiotemporalFallFSM, resolve_bed_polygons_px
from .features_17kp import (
    COCO_L_ANKLE,
    COCO_L_KNEE,
    COCO_NOSE,
    COCO_R_ANKLE,
    COCO_R_KNEE,
    HIP_INDICES,
    SHOULDER_INDICES,
    UPPER_BODY_INDICES,
    bbox_aspect_ratio,
    group_max_confidence,
    in_any_exclusion_polygon,
    torso_inclination_deg,
    weighted_joint_center,
)
from .pose_tracker import TrackedPerson

FEATURE_NAMES = (
    "peak_vy",
    "peak_omega_norm",
    "rapid_drop_1s",
    "direct_collapse_flag",
    "max_ar_post",
    "max_angle_post_norm",
    "min_hratio_post",
    "end_collapsed_flag",
    "post_core_stillness",
    "post_dropout_ratio",
    "lying_hold_ratio",
    "fsm_v2_signal",
)

BIOMECH_SIGN_BOUNDS = (
    +1,  # peak_vy >= 0
    +1,  # peak_omega_norm >= 0
    +1,  # rapid_drop_1s >= 0
    +1,  # direct_collapse_flag >= 0
    +1,  # max_ar_post >= 0
    +1,  # max_angle_post_norm >= 0
    -1,  # min_hratio_post <= 0
    +1,  # end_collapsed_flag >= 0
    -1,  # post_core_stillness <= 0
    +1,  # post_dropout_ratio >= 0
    +1,  # lying_hold_ratio >= 0
    +1,  # fsm_v2_signal >= 0
)


def _infer_frame_size_from_boxes(bbs: np.ndarray) -> Tuple[int, int]:
    if len(bbs) == 0:
        return (640, 480)
    max_y = float(np.max(bbs[:, 3]))
    max_x = float(np.max(bbs[:, 2]))
    if max_x > 700.0:
        return (1280, 720)
    if 0.0 < max_y <= 372.0:
        return (640, 360)
    return (640, 480)


def extract_sequence_features(
    npz_path: Union[str, Path],
    cfg: FallAIConfig,
    use_eof_hold_for_short_clips: bool = True,
    frame_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Trích xuất vector 12 đặc trưng sinh cơ học chuẩn hóa từ chuỗi khớp xương (.npz)."""
    d = np.load(str(npz_path))
    ts = d["timestamps"].astype(np.float64)
    bbs = d["bboxes"].astype(np.float64)
    kps = d["keypoints"].astype(np.float32)
    confs = d["confs"].astype(np.float64) if "confs" in d else np.ones(len(ts), dtype=np.float64) * 0.92
    tids = d["track_ids"].astype(np.int32) if "track_ids" in d else np.ones(len(ts), dtype=np.int32)
    pans = d["cam_panning"].astype(bool) if "cam_panning" in d else np.zeros(len(ts), dtype=bool)
    shifts = d["cam_shifts"].astype(np.float64) if "cam_shifts" in d else np.zeros((len(ts), 2), dtype=np.float64)

    n = len(ts)
    if n < 2:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    eff_size = frame_size if frame_size is not None else _infer_frame_size_from_boxes(bbs)
    fw, fh = eff_size
    bed_polys_px = resolve_bed_polygons_px(cfg.kinematics.bed_exclusion_polygons, eff_size)

    fsm = SpatiotemporalFallFSM(cfg.kinematics, cfg.spi, kp_conf_min=0.22)

    ema_uy = None  # type: Optional[float]
    ema_cx = None  # type: Optional[float]
    ema_cy = None  # type: Optional[float]
    h_ref = 180.0
    up_cnt = 0

    t_v = []  # type: List[float]
    uy_v = []  # type: List[float]
    sc_v = []  # type: List[float]
    ang_v = []  # type: List[float]
    ar_v = []  # type: List[float]
    hr_v = []  # type: List[float]
    up_v = []  # type: List[bool]
    col_v = []  # type: List[bool]
    still_v = []  # type: List[float]
    in_bed_any = False

    peak_vy = 0.0
    peak_vy_idx = 0
    peak_omega = 0.0
    rapid_drop_1s = 0.0

    for i in range(n):
        t = float(ts[i])
        c = float(confs[i])
        is_pan_i = bool(pans[i])
        dx_bg, dy_bg = float(shifts[i, 0]), float(shifts[i, 1])

        if (abs(dx_bg) > 0.1 or abs(dy_bg) > 0.1) and ema_uy is not None:
            ema_uy += dy_bg
            if ema_cx is not None and ema_cy is not None:
                ema_cx += dx_bg
                ema_cy += dy_bg
            uy_v = [u + dy_bg for u in uy_v]

        if c >= 0.22 and (bbs[i, 2] - bbs[i, 0]) > 2.0:
            bb = (float(bbs[i, 0]), float(bbs[i, 1]), float(bbs[i, 2]), float(bbs[i, 3]))
            person = TrackedPerson(max(1, int(tids[i])), bb, kps[i], c, t)
            _ = fsm.step([person], t, frame_size=eff_size, cam_shift_xy=(dx_bg, dy_bg), is_camera_panning=is_pan_i)

            w, h, ar = bbox_aspect_ratio(bb, kps[i], 0.20)
            sh_conf = group_max_confidence(kps[i], SHOULDER_INDICES)
            hip_conf = group_max_confidence(kps[i], HIP_INDICES)
            ankle_conf = group_max_confidence(kps[i], (COCO_L_ANKLE, COCO_R_ANKLE))
            sh = weighted_joint_center(kps[i], SHOULDER_INDICES, 0.20) or weighted_joint_center(kps[i], (COCO_NOSE,), 0.20)
            hp = weighted_joint_center(kps[i], HIP_INDICES, 0.20) or weighted_joint_center(
                kps[i], (COCO_L_KNEE, COCO_R_KNEE, COCO_L_ANKLE, COCO_R_ANKLE), 0.20
            )
            up = weighted_joint_center(kps[i], UPPER_BODY_INDICES, 0.20)
            ang = torso_inclination_deg(sh, hp) if (sh and hp) else (78.0 if ar >= 1.30 else 0.0)
            roi_pt = hp or (0.5 * (bb[0] + bb[2]), bb[3])
            if in_any_exclusion_polygon(roi_pt, bed_polys_px):
                in_bed_any = True

            bottom_clipped = bb[3] >= 0.965 * float(fh)
            sh_true = weighted_joint_center(kps[i], SHOULDER_INDICES, 0.45)
            hp_true = weighted_joint_center(kps[i], HIP_INDICES, 0.45)
            confident_spine = (sh_true is not None and hp_true is not None and sh_conf >= 0.45 and hip_conf >= 0.45)
            confident_upright = confident_spine and (ang <= 36.0)
            spine_len = math.hypot(hp_true[0] - sh_true[0], hp_true[1] - sh_true[1]) if confident_spine else 0.0
            est_h = max(h, 2.20 * spine_len if confident_upright else 0.0)

            raw_uy = up[1] if up is not None else bb[1]
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            alpha_u = min(0.72, max(0.36, 0.82 * c))
            ema_uy = raw_uy if ema_uy is None else (alpha_u * raw_uy + (1.0 - alpha_u) * ema_uy)
            diag = max(36.0, math.hypot(w, h))
            c_shift = math.hypot(cx - ema_cx, cy - ema_cy) / diag if (ema_cx is not None and ema_cy is not None) else 0.0
            ema_cx = cx if ema_cx is None else (0.65 * cx + 0.35 * ema_cx)
            ema_cy = cy if ema_cy is None else (0.65 * cy + 0.35 * ema_cy)

            is_up = (ang <= 35.0) and (ar <= 0.85)
            cand_hr = est_h / max(h_ref, 50.0) if up_cnt > 0 else 1.0
            if is_up and est_h >= 50.0 and (not bottom_clipped or up_cnt == 0) and (up_cnt < 2 or cand_hr >= 0.85):
                h_ref = est_h if up_cnt == 0 else (0.88 * h_ref + 0.12 * est_h)
                up_cnt += 1
            hr = h / max(h_ref, 50.0) if up_cnt > 0 else 1.0
            sc = max(w, h, 2.20 * spine_len, 0.80 * h_ref if up_cnt > 0 else 0.0, 40.0)
            spine_dy_r = ((hp[1] - sh[1]) / max(h_ref, 80.0)) if (sh is not None and hp is not None) else 0.0
            upright_behind_table = confident_upright and (spine_dy_r >= 0.16)

            if confident_upright and bottom_clipped and spine_dy_r >= 0.18 and hr > 0.40 and ar < 1.68:
                is_col = False
            else:
                is_col = (
                    (ang >= 58.0 and ar >= 1.12)
                    or (ar >= 1.30 and hr <= 0.80 and (not upright_behind_table))
                    or (ang >= 58.0 and hr <= 0.74 and ar >= 0.90)
                )

            t_v.append(t)
            uy_v.append(ema_uy)
            sc_v.append(sc)
            ang_v.append(min(ang, 120.0))
            ar_v.append(min(ar, 4.0))
            hr_v.append(min(hr, 1.5))
            up_v.append(is_up or (confident_upright and hr >= 0.72))
            col_v.append(is_col)
            still_v.append(c_shift)

            vy_cands = []
            for win in (4, 6, 8):
                if len(t_v) > win:
                    dt_w = t_v[-1] - t_v[-1 - win]
                    if 0.15 <= dt_w <= 0.95:
                        vy_w = (uy_v[-1] - uy_v[-1 - win]) / (max(sc_v[-1 - win :]) * dt_w)
                        if is_pan_i:
                            vy_w = max(0.0, vy_w - 0.24) if vy_w >= 0.0 else min(0.0, vy_w + 0.24)
                        vy_cands.append(vy_w)
                        om_w = (ang_v[-1] - ang_v[-1 - win]) / dt_w
                        if vy_w > 0.35:
                            peak_omega = max(peak_omega, om_w)
            if vy_cands:
                vy_robust = float(np.median(vy_cands))
                if vy_robust > peak_vy:
                    peak_vy = vy_robust
                    peak_vy_idx = i

            for j in range(len(t_v) - 1, -1, -1):
                if (t_v[-1] - t_v[j]) > 1.15:
                    break
                drop_f = (uy_v[-1] - uy_v[j]) / max(sc_v[j], 40.0)
                if is_pan_i:
                    drop_f = max(0.0, drop_f - 0.12)
                rapid_drop_1s = max(rapid_drop_1s, drop_f)
        else:
            _ = fsm.step([], t, frame_size=eff_size, cam_shift_xy=(dx_bg, dy_bg), is_camera_panning=is_pan_i)

    if use_eof_hold_for_short_clips:
        fsm_confirmed = (len(fsm.active_fallen_ids) > 0) or fsm.has_unrecovered_impact_at_eof(float(ts[-1]))
    else:
        fsm_confirmed = len(fsm.active_fallen_ids) > 0

    if not t_v:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    t_peak = float(ts[peak_vy_idx])
    post_mask = [j for j, tv in enumerate(t_v) if tv >= (t_peak - 0.20)]
    max_ar_post = max((ar_v[j] for j in post_mask), default=ar_v[-1])
    max_ang_post = max((ang_v[j] for j in post_mask), default=ang_v[-1])
    min_hr_post = min((hr_v[j] for j in post_mask), default=hr_v[-1])

    had_up_before = any(up_v[j] and 0.0 <= (t_peak - t_v[j]) <= 1.8 for j in range(len(t_v)))
    had_col_soon = any(col_v[j] and 0.0 <= (t_v[j] - t_peak) <= 1.5 for j in range(len(t_v)))
    direct_collapse = 1.0 if (had_up_before and had_col_soon and not in_bed_any) else 0.0

    post_rec_idxs = [j for j in range(len(t_v)) if t_v[j] > (t_peak + 0.45)]
    if post_rec_idxs and (float(ts[-1]) - t_v[-1]) <= 0.85:
        tail_sub = post_rec_idxs[-min(5, len(post_rec_idxs)) :]
        tail_recovered = sum(
            1 for j in tail_sub if (ang_v[j] <= 35.0 and hr_v[j] >= 0.72 and ar_v[j] <= 0.95)
        ) >= max(2, (len(tail_sub) + 1) // 2)
    else:
        tail_recovered = False

    occluded_after_plunge = (float(ts[-1]) - t_v[-1]) >= 0.60 and peak_vy >= 0.82 and rapid_drop_1s >= 0.30
    end_collapsed = (
        1.0
        if (
            not tail_recovered
            and not in_bed_any
            and (col_v[-1] or max_ar_post >= 1.25 or max_ang_post >= 62.0 or occluded_after_plunge or fsm_confirmed)
        )
        else 0.0
    )

    post_stills = [still_v[j] for j in post_mask[2:]] if len(post_mask) > 2 else still_v[-3:]
    med_still = float(np.median(post_stills)) if post_stills else 0.0

    post_raw_frames = [k for k in range(peak_vy_idx, n)]
    dropout_ratio = float(np.mean([confs[k] < 0.20 for k in post_raw_frames])) if post_raw_frames else 0.0

    lying_frames = sum(1 for j in post_mask if col_v[j])
    lying_hold_ratio = min(1.0, (lying_frames / 15.0) / max(cfg.kinematics.t_lie_sec, 1.0))
    if in_bed_any:
        fsm_confirmed = False

    return np.array(
        [
            float(peak_vy),
            float(peak_omega / 100.0),
            float(rapid_drop_1s),
            float(direct_collapse),
            float(max_ar_post),
            float(max_ang_post / 90.0),
            float(min_hr_post),
            float(end_collapsed),
            float(med_still),
            float(dropout_ratio),
            float(lying_hold_ratio),
            1.0 if fsm_confirmed else 0.0,
        ],
        dtype=np.float64,
    )


class _RollingTrackBiomechState(object):
    """Trạng thái cửa sổ trượt nhân quả 6.0 giây tính 12 đặc trưng sinh cơ học trực tuyến O(1) cho từng Track ID."""

    def __init__(self, max_frames: int = 96) -> None:
        self.t_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.uy_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.sc_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.ang_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.ar_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.hr_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.up_q = deque(maxlen=max_frames)  # type: Deque[bool]
        self.col_q = deque(maxlen=max_frames)  # type: Deque[bool]
        self.st_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.vy_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.om_q = deque(maxlen=max_frames)  # type: Deque[float]
        self.ema_uy = None  # type: Optional[float]
        self.h_ref = 180.0
        self.up_cnt = 0
        self.col_still_accum = 0.0
        self.prev_t = None  # type: Optional[float]

    def step(
        self,
        p: TrackedPerson,
        t_sec: float,
        pk: Optional[PersonKinematics],
        t_lie_sec: float,
        dy_bg: float = 0.0,
        is_pan: bool = False,
    ) -> np.ndarray:
        if abs(dy_bg) > 0.1 and self.ema_uy is not None:
            self.ema_uy += dy_bg
            self.uy_q = deque([u + dy_bg for u in self.uy_q], maxlen=self.uy_q.maxlen)

        dt_s = max(0.0, min(0.4, t_sec - self.prev_t)) if self.prev_t is not None else (1.0 / 15.0)
        self.prev_t = t_sec

        bb = p.bbox_xyxy
        w, h, ar = bbox_aspect_ratio(bb, p.keypoints_xyc, 0.20)
        sh_conf = group_max_confidence(p.keypoints_xyc, SHOULDER_INDICES)
        hip_conf = group_max_confidence(p.keypoints_xyc, HIP_INDICES)
        sh = weighted_joint_center(p.keypoints_xyc, SHOULDER_INDICES, 0.20)
        hp = weighted_joint_center(p.keypoints_xyc, HIP_INDICES, 0.20)
        up = weighted_joint_center(p.keypoints_xyc, UPPER_BODY_INDICES, 0.20)
        raw_uy = up[1] if up is not None else bb[1]
        alpha_u = min(0.72, max(0.36, 0.82 * p.det_conf))
        self.ema_uy = raw_uy if self.ema_uy is None else (alpha_u * raw_uy + (1.0 - alpha_u) * self.ema_uy)

        ang = pk.torso_angle if pk is not None else 0.0
        hr = pk.height_ratio if pk is not None else 1.0
        st_m = pk.motion_energy if pk is not None else 0.0
        in_bed = pk.in_bed_roi if pk is not None else False
        bottom_clip = pk.bottom_clipped if pk is not None else False

        is_up = (ang <= 35.0) and (ar <= 0.85)
        conf_spine = (sh is not None and hp is not None and sh_conf >= 0.45 and hip_conf >= 0.45)
        conf_up_spine = conf_spine and (ang <= 36.0)
        spine_len = math.hypot(hp[0] - sh[0], hp[1] - sh[1]) if conf_spine else 0.0
        est_h = max(h, 2.20 * spine_len if conf_up_spine else 0.0)
        cand_hr = est_h / max(self.h_ref, 50.0) if self.up_cnt > 0 else 1.0
        if is_up and est_h >= 50.0 and (not bottom_clip or self.up_cnt == 0) and (self.up_cnt < 2 or cand_hr >= 0.85):
            self.h_ref = est_h if self.up_cnt == 0 else (0.88 * self.h_ref + 0.12 * est_h)
            self.up_cnt += 1
        sc = max(w, h, 2.20 * spine_len, 0.80 * self.h_ref if self.up_cnt > 0 else 0.0, 40.0)

        spine_dy_r = ((hp[1] - sh[1]) / max(self.h_ref, 80.0)) if (sh is not None and hp is not None) else 0.0
        upright_behind_table = conf_up_spine and (spine_dy_r >= 0.16)
        if conf_up_spine and bottom_clip and spine_dy_r >= 0.18 and hr > 0.40 and ar < 1.68:
            is_col = False
        else:
            is_col = (
                (pk is not None and pk.state in (PostureState.LYING_VERIFY, PostureState.FALLEN_CONFIRMED))
                or (ang >= 58.0 and ar >= 1.12)
                or (ar >= 1.30 and hr <= 0.80 and (not upright_behind_table))
                or (ang >= 58.0 and hr <= 0.74 and ar >= 0.90)
            )

        if is_col and (not in_bed) and (not bottom_clip) and st_m <= 0.085:
            self.col_still_accum = min(10.0, self.col_still_accum + dt_s)
        elif is_up and hr >= 0.76:
            self.col_still_accum = 0.0
        else:
            self.col_still_accum = max(0.0, self.col_still_accum - 0.5 * dt_s)

        self.t_q.append(t_sec)
        self.uy_q.append(self.ema_uy)
        self.sc_q.append(sc)
        self.ang_q.append(min(ang, 120.0))
        self.ar_q.append(min(ar, 4.0))
        self.hr_q.append(min(hr, 1.5))
        self.up_q.append(is_up)
        self.col_q.append(is_col)
        self.st_q.append(st_m)

        vy_r, om_r = 0.0, 0.0
        if len(self.t_q) > 4:
            t_l = list(self.t_q)
            uy_l = list(self.uy_q)
            sc_l = list(self.sc_q)
            ang_l = list(self.ang_q)
            cands = []
            for win in (4, 6, 8):
                if len(t_l) > win:
                    dt_w = t_l[-1] - t_l[-1 - win]
                    if 0.15 <= dt_w <= 0.95:
                        vw = (uy_l[-1] - uy_l[-1 - win]) / (max(sc_l[-1 - win :]) * dt_w)
                        if is_pan:
                            vw = max(0.0, vw - 0.24) if vw >= 0.0 else min(0.0, vw + 0.24)
                        cands.append(vw)
                        if vw > 0.35:
                            om_r = max(om_r, (ang_l[-1] - ang_l[-1 - win]) / dt_w)
            if cands:
                vy_r = float(np.median(cands))

        self.vy_q.append(vy_r)
        self.om_q.append(om_r)

        if len(self.t_q) < 3 or in_bed:
            return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

        t_l = list(self.t_q)
        vy_l = list(self.vy_q)
        uy_l = list(self.uy_q)
        sc_l = list(self.sc_q)
        ar_l = list(self.ar_q)
        ang_l = list(self.ang_q)
        hr_l = list(self.hr_q)
        up_l = list(self.up_q)
        col_l = list(self.col_q)
        st_l = list(self.st_q)

        peak_idx = int(np.argmax(vy_l))
        peak_vy = float(vy_l[peak_idx])
        peak_om = float(max(self.om_q))
        t_peak = t_l[peak_idx]

        rapid_drop_1s = 0.0
        for k in range(len(t_l)):
            for j in range(k - 1, -1, -1):
                if (t_l[k] - t_l[j]) > 1.15:
                    break
                rapid_drop_1s = max(rapid_drop_1s, (uy_l[k] - uy_l[j]) / max(sc_l[j], 40.0))

        post_m = [j for j, tv in enumerate(t_l) if tv >= (t_peak - 0.20)]
        max_ar_p = max((ar_l[j] for j in post_m), default=ar_l[-1])
        max_ang_p = max((ang_l[j] for j in post_m), default=ang_l[-1])
        min_hr_p = min((hr_l[j] for j in post_m), default=hr_l[-1])

        had_up = any(up_l[j] and 0.0 <= (t_peak - t_l[j]) <= 1.8 for j in range(len(t_l)))
        had_col = any(col_l[j] and 0.0 <= (t_l[j] - t_peak) <= 1.5 for j in range(len(t_l)))
        direct_col = 1.0 if (had_up and had_col) else 0.0

        end_col = 1.0 if col_l[-1] else 0.0
        post_st = [st_l[j] for j in post_m[2:]] if len(post_m) > 2 else st_l[-3:]
        med_st = float(np.median(post_st)) if post_st else 0.0
        lie_elapsed = max(pk.lying_elapsed_sec if pk is not None else 0.0, self.col_still_accum)
        hold_ratio = min(1.0, lie_elapsed / max(t_lie_sec, 1.0))
        fsm_sig = 1.0 if (pk is not None and pk.state == PostureState.FALLEN_CONFIRMED) else 0.0

        return np.array(
            [
                peak_vy,
                peak_om / 100.0,
                rapid_drop_1s,
                direct_col,
                max_ar_p,
                max_ang_p / 90.0,
                min_hr_p,
                end_col,
                med_st,
                0.0,
                hold_ratio,
                fsm_sig,
            ],
            dtype=np.float64,
        )


class RollingCausalBiomechTable(object):
    """Bảng quản lý trạng thái đặc trưng sinh cơ học trực tuyến đa người có giới hạn LRU (max_tracks=64)."""

    def __init__(self, max_cached_tracks: int = 64) -> None:
        self._max_tracks = max_cached_tracks
        self._table = {}  # type: Dict[int, _RollingTrackBiomechState]
        self._last_step = {}  # type: Dict[int, int]
        self._clock = 0

    @property
    def cached_track_count(self) -> int:
        return len(self._table)

    def reset(self) -> None:
        self._table.clear()
        self._last_step.clear()
        self._clock = 0

    def step_person(
        self,
        p: TrackedPerson,
        t_sec: float,
        pk: Optional[PersonKinematics],
        t_lie_sec: float,
        dy_bg: float = 0.0,
        is_pan: bool = False,
    ) -> np.ndarray:
        self._clock += 1
        tid = int(p.track_id)
        self._last_step[tid] = self._clock
        st = self._table.setdefault(tid, _RollingTrackBiomechState())
        if len(self._table) > self._max_tracks:
            for old_id, _ in sorted(self._last_step.items(), key=lambda kv: kv[1]):
                if len(self._table) <= self._max_tracks:
                    break
                if old_id != tid:
                    self._table.pop(old_id, None)
                    self._last_step.pop(old_id, None)
        return st.step(p, t_sec, pk, t_lie_sec=t_lie_sec, dy_bg=dy_bg, is_pan=is_pan)


def combine_specialist_probs(p_tcn: float, p_bio: float, f_bio: np.ndarray) -> float:
    """Hợp nhất Chuyên gia Đa góc nhìn (Viewpoint-Adaptive Specialist Gate)."""
    base = 0.35 * float(p_tcn) + 0.65 * float(p_bio)
    end_col = float(f_bio[7]) >= 0.5
    fsm_sig = float(f_bio[11]) >= 0.5
    if p_tcn >= 0.86 and end_col:
        base = max(base, 0.72 * float(p_tcn) + 0.28 * float(p_bio))
    if p_bio >= 0.64 and fsm_sig:
        base = max(base, 0.82 * float(p_bio) + 0.18 * float(p_tcn))
    return float(base)


class CalibratedHybridModel(object):
    """Bộ phân loại Logistic chính quy hóa L2 kèm Ràng buộc Dấu Vật lý (Sign-Constrained PGD)."""

    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        weights: np.ndarray,
        bias: float,
        threshold: float = 0.50,
        l2_reg: float = 1.0,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.threshold = float(threshold)
        self.l2_reg = float(l2_reg)

    @staticmethod
    def fit(
        X_train: np.ndarray,
        y_train: np.ndarray,
        l2_reg: float = 1.2,
        lr: float = 0.15,
        epochs: int = 800,
        enforce_physical_signs: bool = True,
    ) -> "CalibratedHybridModel":
        mean = np.mean(X_train, axis=0)
        scale = np.where(np.std(X_train, axis=0) > 1e-6, np.std(X_train, axis=0), 1.0)
        Xn = (X_train - mean) / scale
        n, d = Xn.shape
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        y = y_train.astype(np.float64)
        pos_w = max(0.5, (n - np.sum(y)) / max(np.sum(y), 1.0))

        for _ in range(epochs):
            z = np.clip(Xn @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            sample_w = np.where(y == 1.0, pos_w, 1.0)
            err = (p - y) * sample_w
            grad_w = (Xn.T @ err) / n + (l2_reg / n) * w
            grad_b = float(np.mean(err))
            w -= lr * grad_w
            b -= lr * grad_b
            if enforce_physical_signs and d == len(BIOMECH_SIGN_BOUNDS):
                for j, sgn in enumerate(BIOMECH_SIGN_BOUNDS):
                    if sgn > 0 and w[j] < 0.0:
                        w[j] = 0.0
                    elif sgn < 0 and w[j] > 0.0:
                        w[j] = 0.0

        return CalibratedHybridModel(mean=mean, scale=scale, weights=w, bias=b, threshold=0.50, l2_reg=l2_reg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        Xn = (X2 - self.mean) / self.scale
        z = np.clip(Xn @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(np.int32)

    def save_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "mean": [round(float(x), 6) for x in self.mean],
            "scale": [round(float(x), 6) for x in self.scale],
            "weights": [round(float(x), 6) for x in self.weights],
            "bias": round(float(self.bias), 6),
            "threshold": round(float(self.threshold), 4),
            "l2_reg": round(float(self.l2_reg), 4),
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @staticmethod
    def load_json(path: Union[str, Path]) -> "CalibratedHybridModel":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return CalibratedHybridModel(
            mean=np.array(raw["mean"], dtype=np.float64),
            scale=np.array(raw["scale"], dtype=np.float64),
            weights=np.array(raw["weights"], dtype=np.float64),
            bias=float(raw["bias"]),
            threshold=float(raw["threshold"]),
            l2_reg=float(raw.get("l2_reg", 1.0)),
        )
