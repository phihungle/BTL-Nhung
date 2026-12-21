#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiền xử lý khung hình thiếu sáng IR (850nm), lọc Kalman 17 khớp cho nhiều người
và phát hiện xoay camera PTZ bằng optical flow Lucas-Kanade.
"""

import math
from typing import Dict, Optional, Sequence, Tuple
import cv2
import numpy as np


class AdaptiveNightIREnhancer(object):
    """Theo dõi độ sáng ban đêm (IR 850nm) và độ mờ khung hình để điều chỉnh ngưỡng nhận diện."""

    def __init__(
        self,
        low_luma_thresh: float = 75.0,
        low_contrast_thresh: float = 60.0,
        blur_laplacian_thresh: float = 45.0,
    ) -> None:
        self._low_luma = low_luma_thresh
        self._low_contrast = low_contrast_thresh
        self._blur_thresh = blur_laplacian_thresh
        self._periodic_idx = 0
        self._cached_state = None  # type: Optional[Tuple[bool, bool, float, float]]
        # Bảng tra LUT 256 mức nâng sáng vùng tối/ngược sáng (0.1 ms, không làm cháy vùng cửa sổ sáng)
        xs = np.arange(256, dtype=np.float32) / 255.0
        lifted = np.power(np.maximum(xs, 1e-6), 0.72) * 255.0
        blend = np.clip((145.0 - np.arange(256, dtype=np.float32)) / 95.0, 0.0, 1.0)
        lut_vals = np.clip(blend * lifted + (1.0 - blend) * np.arange(256, dtype=np.float32), 0.0, 255.0)
        self._shadow_lut = lut_vals.astype(np.uint8)

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, bool, float, float]:
        """Đo nhanh độ sáng/độ nét 64×36 và nâng sáng nhẹ vùng tối/ngược sáng qua LUT."""
        thumb = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
        thumb_gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(thumb_gray))
        p10, p90 = np.percentile(thumb_gray, [10, 90])
        contrast_span = float(p90 - p10)
        lower_p25 = float(np.percentile(thumb_gray[18:, :], 25))
        sat_span = float(np.mean(np.max(thumb, axis=2) - np.min(thumb, axis=2)))
        lap_var = float(cv2.Laplacian(thumb_gray, cv2.CV_32F).var())

        backlit_shadow = (contrast_span >= 135.0) and (lower_p25 < 48.0)
        is_ir_or_dark = (mean_luma < self._low_luma) or (sat_span < 10.0 and contrast_span < self._low_contrast) or backlit_shadow
        is_blurry = lap_var < self._blur_thresh
        out_bgr = cv2.LUT(frame_bgr, self._shadow_lut) if is_ir_or_dark else frame_bgr
        return out_bgr, bool(is_ir_or_dark), bool(is_blurry), mean_luma, lap_var

    def process_periodic(
        self, frame_bgr: np.ndarray, period_frames: int = 15
    ) -> Tuple[np.ndarray, bool, bool, float, float]:
        """Đo định kỳ mỗi period_frames (~1 giây @ 15 FPS) để tiết kiệm CPU trên Jetson Nano."""
        p = max(1, int(period_frames))
        if self._cached_state is None or (self._periodic_idx % p == 0):
            _, ir_f, bl_f, luma, lvar = self.process(frame_bgr)
            self._cached_state = (ir_f, bl_f, luma, lvar)
        self._periodic_idx += 1
        ir_f, bl_f, luma, lvar = self._cached_state
        out_bgr = cv2.LUT(frame_bgr, self._shadow_lut) if ir_f else frame_bgr
        return out_bgr, ir_f, bl_f, luma, lvar

    def adaptive_det_conf(self, base_conf: float, is_ir_or_dark: bool, is_blurry: bool) -> float:
        """Tự động hạ ngưỡng bắt người hợp lý khi phòng tắt đèn (IR) hoặc nhòe chuyển động."""
        if is_ir_or_dark:
            return min(base_conf, 0.20)
        if is_blurry:
            return min(base_conf, 0.22)
        return base_conf


class SkeletonKalmanPreprocessor(object):
    """Bộ lọc làm mượt động học α-β cho từng khớp & thu hồi bộ nhớ LRU O(1) chống tràn RAM 24/7."""

    def __init__(
        self,
        alpha_pos: float = 0.85,
        beta_vel: float = 0.25,
        max_hold_frames: int = 3,
        max_cached_tracks: int = 64,
    ) -> None:
        self._alpha = alpha_pos
        self._beta = beta_vel
        self._max_hold = max_hold_frames
        self._max_tracks = max_cached_tracks
        self._pos = {}  # type: Dict[int, np.ndarray]
        self._vel = {}  # type: Dict[int, np.ndarray]
        self._miss = {}  # type: Dict[int, np.ndarray]
        self._last_step = {}  # type: Dict[int, int]
        self._last_ts = {}  # type: Dict[int, float]
        self._step_clock = 0

    @property
    def cached_track_count(self) -> int:
        return len(self._pos)

    def reset(self) -> None:
        self._pos.clear()
        self._vel.clear()
        self._miss.clear()
        self._last_step.clear()
        self._last_ts.clear()
        self._step_clock = 0

    def prune_stale_tracks(self, active_ids: Sequence[int] = ()) -> None:
        keep = set(int(x) for x in active_ids)
        if len(self._pos) <= self._max_tracks:
            return
        ordered = sorted(self._last_step.items(), key=lambda kv: kv[1])
        for tid, _ in ordered:
            if len(self._pos) <= self._max_tracks:
                break
            if tid not in keep:
                self._pos.pop(tid, None)
                self._vel.pop(tid, None)
                self._miss.pop(tid, None)
                self._last_step.pop(tid, None)
                self._last_ts.pop(tid, None)

    def update(
        self,
        track_id: int,
        raw_kps: np.ndarray,
        conf_min: float = 0.20,
        timestamp_sec: Optional[float] = None,
    ) -> np.ndarray:
        self._step_clock += 1
        prev_seen = self._last_step.get(track_id, self._step_clock)
        self._last_step[track_id] = self._step_clock
        if timestamp_sec is not None:
            t_now = float(timestamp_sec)
            prev_ts = self._last_ts.get(track_id, t_now)
            self._last_ts[track_id] = t_now
            gap_exceeded = (t_now - prev_ts) > 0.55 or (t_now < prev_ts - 0.50)
        else:
            gap_exceeded = (self._step_clock - prev_seen) > 8
        out = raw_kps.copy()

        # Nếu track bị gián đoạn nhiều bước rồi mới xuất hiện lại, khởi tạo lại vị trí để tránh kéo vệt giả
        # (Ưu tiên kiểm tra theo timestamp_sec thực để bất biến với số lượng người trong phòng!)
        if (track_id not in self._pos) or gap_exceeded:
            self._pos[track_id] = raw_kps[:, :2].copy()
            self._vel[track_id] = np.zeros((17, 2), dtype=np.float32)
            self._miss[track_id] = np.zeros(17, dtype=np.int32)
            if len(self._pos) > self._max_tracks:
                self.prune_stale_tracks([track_id])
            return out

        pos = self._pos[track_id]
        vel = self._vel[track_id]
        miss = self._miss[track_id]

        for k in range(17):
            pred_xy = pos[k] + vel[k]
            if raw_kps[k, 2] >= conf_min:
                if np.linalg.norm(pos[k]) <= 1.0 or miss[k] > self._max_hold:
                    pos[k] = raw_kps[k, :2]
                    vel[k] = 0.0
                else:
                    res = raw_kps[k, :2] - pred_xy
                    eff_alpha = self._alpha if float(raw_kps[k, 2]) >= 0.52 else (0.68 * self._alpha)
                    eff_beta = self._beta if float(raw_kps[k, 2]) >= 0.52 else (0.50 * self._beta)
                    pos[k] = pred_xy + eff_alpha * res
                    vel[k] = (1.0 - eff_beta) * vel[k] + eff_beta * res
                miss[k] = 0
                out[k, :2] = pos[k]
            else:
                miss[k] += 1
                vel[k] *= 0.6
                if miss[k] <= self._max_hold and np.linalg.norm(pos[k]) > 1.0:
                    pos[k] = pred_xy
                    out[k, :2] = pos[k]
                    out[k, 2] = 0.22
        return out


class CameraEgoMotionGuard(object):
    """Phát hiện & bù chuyển động xoay/rung toàn cục của Camera PTZ (Pyramidal LK + Robust Median)."""

    def __init__(
        self,
        pan_speed_px_per_frame: float = 3.2,
        cooldown_frames: int = 2,
    ) -> None:
        self._pan_thresh = pan_speed_px_per_frame
        self._cooldown_max = cooldown_frames
        self._prev_gray = None  # type: Optional[np.ndarray]
        self._prev_boxes = ()  # type: Tuple[Tuple[float, float, float, float], ...]
        self._hann = None  # type: Optional[np.ndarray]
        self._cooldown = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_boxes = ()
        self._cooldown = 0

    def update(
        self,
        frame_bgr: np.ndarray,
        fg_boxes: Sequence[Tuple[float, float, float, float]] = (),
    ) -> Tuple[float, float, bool]:
        h, w = frame_bgr.shape[:2]
        sw, sh = 160, 90
        curr_gray = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = curr_gray
            self._prev_boxes = tuple(fg_boxes)
            return 0.0, 0.0, False

        sx, sy = float(sw) / max(w, 1), float(sh) / max(h, 1)
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        mask[:14, :] = 0
        mask[-6:, :] = 0
        for x1, y1, x2, y2 in list(self._prev_boxes) + list(fg_boxes):
            ix1, iy1 = max(0, int(x1 * sx) - 3), max(0, int(y1 * sy) - 3)
            ix2, iy2 = min(sw, int(x2 * sx) + 3), min(sh, int(y2 * sy) + 3)
            if (ix2 - ix1) * (iy2 - iy1) < 0.65 * sw * sh:
                mask[iy1:iy2, ix1:ix2] = 0

        dx, dy = 0.0, 0.0
        used_lk = False
        pts0 = cv2.goodFeaturesToTrack(self._prev_gray, maxCorners=80, qualityLevel=0.01, minDistance=5, mask=mask)
        if pts0 is not None and len(pts0) >= 6:
            pts1, st, err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, curr_gray, pts0, None, winSize=(15, 15), maxLevel=2
            )
            if pts1 is not None and st is not None:
                valid = st.flatten() == 1
                if err is not None:
                    valid = valid & (err.flatten() < 25.0)
                if int(np.sum(valid)) >= 5:
                    dxy = pts1[valid].reshape(-1, 2) - pts0[valid].reshape(-1, 2)
                    dx = float(np.median(dxy[:, 0]) * (float(w) / sw))
                    dy = float(np.median(dxy[:, 1]) * (float(h) / sh))
                    used_lk = True

        if not used_lk:
            if self._hann is None or self._hann.shape != (sh, sw):
                self._hann = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
            (shift_x, shift_y), response = cv2.phaseCorrelate(
                self._prev_gray.astype(np.float32), curr_gray.astype(np.float32), self._hann
            )
            if response >= 0.15:
                dx = float(shift_x * (float(w) / sw))
                dy = float(shift_y * (float(h) / sh))

        if abs(dx) < 0.35:
            dx = 0.0
        if abs(dy) < 0.35:
            dy = 0.0

        self._prev_gray = curr_gray
        self._prev_boxes = tuple(fg_boxes)

        mag = math.hypot(dx, dy)
        if mag >= self._pan_thresh:
            self._cooldown = self._cooldown_max

        is_panning = self._cooldown > 0
        if self._cooldown > 0 and mag < self._pan_thresh:
            self._cooldown -= 1

        return dx, dy, is_panning
