#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Máy trạng thái phát hiện té ngã đa người (SpatiotemporalFallFSM).
Hỗ trợ Python 3.6.9+ trên Jetson Nano; xử lý kiểm tra mép khung hình, ngã dọc trục camera,
chống báo giả chống đẩy/ngồi bàn, bàn giao Track ID khi mất dấu và đếm đủ thời gian T_LIE.
"""

from collections import deque
from enum import Enum
import math
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .config_loader import KinematicsFSMConfig, SPIProtocolConfig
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
    is_person_resting_in_bed,
    is_plank_arm_propped,
    normalized_drop_velocity,
    normalized_motion_energy,
    torso_inclination_deg,
    weighted_joint_center,
)


class PostureState(Enum):
    STANDING_OR_SITTING = "STANDING_OR_SITTING"
    FALL_IMPACT = "FALL_IMPACT"
    LYING_VERIFY = "LYING_VERIFY"
    FALLEN_CONFIRMED = "FALLEN_CONFIRMED"


class PersonKinematics(object):
    def __init__(
        self,
        track_id: int,
        vy: float,
        v_radial: float,
        angular_rate: float,
        torso_angle: float,
        aspect_ratio: float,
        height_ratio: float,
        upper_drop_ratio: float,
        motion_energy: float,
        in_bed_roi: bool,
        bottom_clipped: bool,
        state: PostureState,
        lying_elapsed_sec: float,
    ) -> None:
        self.track_id = track_id
        self.vy = vy
        self.v_radial = v_radial
        self.angular_rate = angular_rate
        self.torso_angle = torso_angle
        self.aspect_ratio = aspect_ratio
        self.height_ratio = height_ratio
        self.upper_drop_ratio = upper_drop_ratio
        self.motion_energy = motion_energy
        self.in_bed_roi = in_bed_roi
        self.bottom_clipped = bottom_clipped
        self.state = state
        self.lying_elapsed_sec = lying_elapsed_sec


class FrameAIDecision(object):
    def __init__(
        self,
        cmd_byte: int,
        arg_byte: int,
        cmd_name: str,
        active_fallen_ids: List[int],
        persons: Dict[int, PersonKinematics],
        timestamp_sec: float,
    ) -> None:
        self.cmd_byte = cmd_byte
        self.arg_byte = arg_byte
        self.cmd_name = cmd_name
        self.active_fallen_ids = active_fallen_ids
        self.persons = persons
        self.timestamp_sec = timestamp_sec


class _ImpactAnchor(object):
    def __init__(
        self,
        source_tid: int,
        cx: float,
        cy: float,
        body_scale: float,
        h_upright_ref: float,
        uy_upright_ref: float,
        impact_sec: float,
        lying_start_sec: Optional[float],
        lying_accum_sec: float,
        last_seen_sec: float,
        impact_peak_vy: float = 0.0,
    ) -> None:
        self.source_tid = source_tid
        self.cx = cx
        self.cy = cy
        self.body_scale = body_scale
        self.h_upright_ref = h_upright_ref
        self.uy_upright_ref = uy_upright_ref
        self.impact_sec = impact_sec
        self.lying_start_sec = lying_start_sec
        self.lying_accum_sec = lying_accum_sec
        self.last_seen_sec = last_seen_sec
        self.impact_peak_vy = impact_peak_vy


class _TrackMemory(object):
    def __init__(self, track_id: int, max_hist: int, first_seen_sec: float, last_seen_sec: float) -> None:
        self.track_id = track_id
        self.max_hist = max_hist
        self.state = PostureState.STANDING_OR_SITTING
        self.upper_x_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.upper_y_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.bbox_h_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.angle_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.elong_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.time_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.vy_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.upright_time_hist = deque(maxlen=max_hist)  # type: Deque[float]
        self.lying_uy_win = deque(maxlen=16)  # type: Deque[float]
        self.prev_kps = None  # type: Optional[np.ndarray]
        self.prev_det_sec = -999.0
        self.ema_ux = None  # type: Optional[float]
        self.ema_uy = None  # type: Optional[float]
        self.ema_cx = None  # type: Optional[float]
        self.ema_cy = None  # type: Optional[float]
        self.h_upright_ref = 180.0
        self.uy_upright_ref = 180.0
        self.area_upright_ref = 18000.0
        self.upright_samples = 0
        self.human_verified = False
        self.verified_floor_bbox = None  # type: Optional[Tuple[float, float, float, float]]
        self.last_bbox = (0.0, 0.0, 0.0, 0.0)
        self.last_cx = 0.0
        self.last_cy = 0.0
        self.last_scale = 150.0
        self.last_collapsed = False
        self.last_in_bed = False
        self.last_border_exiting = False
        self.first_seen_sec = first_seen_sec
        self.last_seen_sec = last_seen_sec
        self.last_impact_sec = -999.0
        self.impact_peak_vy = 0.0
        self.syncope_slump_active = False
        self.impact_cx = 0.0
        self.impact_cy = 0.0
        self.floor_pinned = False
        self.sitting_pause_accum = 0.0
        self.plank_prop_accum = 0.0
        self.boot_flat_still_accum = 0.0
        self.lying_start_sec = None  # type: Optional[float]
        self.lying_accum_sec = 0.0
        self.prev_step_sec = None  # type: Optional[float]
        self.not_lying_since_sec = None  # type: Optional[float]
        self.up_start_sec = None  # type: Optional[float]


def resolve_bed_polygons_px(
    raw_polygons: Sequence[Sequence[Tuple[float, float]]],
    frame_size: Tuple[int, int],
) -> Tuple[Tuple[Tuple[float, float], ...], ...]:
    """Tự động quy đổi đa giác chuẩn hóa [0..1] sang tọa độ pixel thực theo đúng kích thước khung hình."""
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    resolved = []  # type: List[Tuple[Tuple[float, float], ...]]
    for poly in raw_polygons:
        if not poly:
            continue
        is_norm = all(0.0 <= pt[0] <= 1.05 and 0.0 <= pt[1] <= 1.05 for pt in poly)
        if is_norm:
            resolved.append(tuple((float(pt[0] * fw), float(pt[1] * fh)) for pt in poly))
        else:
            resolved.append(tuple((float(pt[0]), float(pt[1])) for pt in poly))
    return tuple(resolved)


class SpatiotemporalFallFSM(object):
    """Máy trạng thái phát hiện té ngã cho nhiều người (kiểm tra biên ảnh, góc nhìn, PTZ, IR và Bed ROI)."""

    def __init__(
        self,
        kin_cfg: KinematicsFSMConfig,
        spi_cfg: SPIProtocolConfig,
        kp_conf_min: float = 0.22,
        ghost_hold_sec: float = 2.8,
        zombie_clear_timeout_sec: float = 15.0,
    ) -> None:
        self._cfg = kin_cfg
        self._spi = spi_cfg
        self._kp_conf = kp_conf_min
        self._ghost_hold_sec = ghost_hold_sec
        self._zombie_timeout = zombie_clear_timeout_sec
        self._tracks = {}  # type: Dict[int, _TrackMemory]
        self._fallen_ids = set()  # type: Set[int]
        self._fallen_zones = {}  # type: Dict[int, Tuple[float, float, float]]
        self._anchors = []  # type: List[_ImpactAnchor]

    @property
    def active_fallen_ids(self) -> List[int]:
        return sorted(self._fallen_ids)

    def get_track_wall_lying_sec(self, track_id: int, now_sec: float) -> float:
        """Trả về thời gian nằm thực tế liên tục theo đồng hồ (giây) từ lúc vào LYING_VERIFY."""
        mem = self._tracks.get(int(track_id))
        if mem is None or mem.state != PostureState.LYING_VERIFY or mem.lying_start_sec is None:
            return 0.0
        return max(0.0, float(now_sec - mem.lying_start_sec))

    def confirm_external_fall(self, track_id: int) -> bool:
        """
        Cho phép tầng Mạng nhân quả / Bộ phân loại hợp nhất xác nhận ca ngã trực tiếp vào trong FSM
        để dùng chung cơ chế quản lý _fallen_ids, chống lỗi rò Zombie-ID khi người ngã đứng dậy đổi ID!
        Trả về True nếu đây là ca ngã mới chưa có trong _fallen_ids.
        """
        mem = self._tracks.get(track_id)
        if mem is None or mem.last_in_bed:
            return False
        mem.state = PostureState.FALLEN_CONFIRMED
        mem.up_start_sec = None
        if track_id not in self._fallen_ids:
            self._fallen_ids.add(track_id)
            self._fallen_zones[track_id] = (mem.last_cx, mem.last_cy, mem.last_scale)
            return True
        return False

    def has_unrecovered_impact_at_eof(self, end_sec: float, min_post_sec: float = 0.20) -> bool:
        """Chỉ dùng cho chế độ đánh giá tương thích tập clip ngắn bị cắt cụt < 2s (như URFD gốc)."""
        if self._fallen_ids:
            return True
        for m in self._tracks.values():
            if m.last_in_bed or m.last_border_exiting:
                continue
            still_collapsed = m.last_collapsed or (
                m.not_lying_since_sec is not None and (end_sec - m.not_lying_since_sec) <= 0.35
            )
            if m.state == PostureState.LYING_VERIFY and m.lying_start_sec is not None:
                if ((end_sec - m.lying_start_sec) >= min_post_sec or m.lying_accum_sec >= min_post_sec) and still_collapsed:
                    return True
            if m.state == PostureState.FALL_IMPACT and still_collapsed and (end_sec - m.last_impact_sec) <= 1.5:
                return True
        return False

    def reset(self) -> None:
        self._tracks.clear()
        self._fallen_ids.clear()
        self._fallen_zones.clear()
        self._anchors.clear()

    def _apply_camera_ego_shift(self, dx_bg: float, dy_bg: float) -> None:
        if abs(dx_bg) < 0.25 and abs(dy_bg) < 0.25:
            return
        for m in self._tracks.values():
            if m.ema_ux is not None:
                m.ema_ux += dx_bg
            if m.ema_uy is not None:
                m.ema_uy += dy_bg
            if m.ema_cx is not None:
                m.ema_cx += dx_bg
            if m.ema_cy is not None:
                m.ema_cy += dy_bg
            m.uy_upright_ref += dy_bg
            m.impact_cx += dx_bg
            m.impact_cy += dy_bg
            m.upper_x_hist = deque([x + dx_bg for x in m.upper_x_hist], maxlen=m.max_hist)
            m.upper_y_hist = deque([y + dy_bg for y in m.upper_y_hist], maxlen=m.max_hist)
            m.lying_uy_win = deque([y + dy_bg for y in m.lying_uy_win], maxlen=16)
        for anc in self._anchors:
            anc.cx += dx_bg
            anc.cy += dy_bg
            anc.uy_upright_ref += dy_bg

    def _try_handover_anchor(
        self,
        mem: _TrackMemory,
        bbox_xyxy: Tuple[float, float, float, float],
        now: float,
        seen_tids: Optional[Set[int]] = None,
    ) -> bool:
        cx = 0.5 * (bbox_xyxy[0] + bbox_xyxy[2])
        cy = 0.5 * (bbox_xyxy[1] + bbox_xyxy[3])
        best_idx = -1
        best_dist = 1e9
        for idx, anc in enumerate(self._anchors):
            # Giữ neo tới 6.5s tính từ pha va chạm để không mất bộ đếm khi đổi ID muộn!
            if (now - anc.last_seen_sec) > 3.2 or (now - anc.impact_sec) > 6.5:
                continue
            if seen_tids is not None:
                if anc.source_tid in seen_tids:
                    continue
            elif anc.source_tid in self._tracks and (now - self._tracks[anc.source_tid].last_seen_sec) < 0.05:
                continue
            dist = math.hypot(cx - anc.cx, cy - anc.cy)
            if dist <= max(150.0, 1.35 * anc.body_scale) and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            anc = self._anchors.pop(best_idx)
            # Xóa ngay track cũ đã bàn giao để không sinh bóng ma (phantom ghost) tự cộng giờ nằm nền!
            if anc.source_tid != mem.track_id and anc.source_tid not in self._fallen_ids:
                self._tracks.pop(anc.source_tid, None)
            mem.h_upright_ref = anc.h_upright_ref
            mem.uy_upright_ref = anc.uy_upright_ref
            mem.upright_samples = 5
            mem.human_verified = True
            mem.last_impact_sec = anc.impact_sec
            mem.impact_peak_vy = anc.impact_peak_vy
            mem.impact_cx = anc.cx
            mem.impact_cy = anc.cy
            mem.floor_pinned = True
            if anc.lying_start_sec is not None:
                mem.state = PostureState.LYING_VERIFY
                mem.lying_start_sec = anc.lying_start_sec
                gap_add = max(0.0, min(1.5, now - anc.last_seen_sec))
                mem.lying_accum_sec = max(anc.lying_accum_sec, 0.0) + gap_add
            else:
                mem.state = PostureState.FALL_IMPACT
            return True
        return False

    def _try_handover_recent_upright_collapse(
        self,
        mem: _TrackMemory,
        p: object,
        now: float,
        bed_polys_px: Tuple[Tuple[Tuple[float, float], ...], ...],
        seen_tids: Set[int],
    ) -> bool:
        """
        Cứu đứt gãy Track ID dọc -> ngang khi nhòe/phòng tối (Aspect-Flip Blur Handover):
        Khi một người đứng thẳng (upright_samples >= 3) ngã sập nhanh trong phòng tối khiến IoU đứng-ngang < 0.25
        và ByteTrack sinh ID mới nằm ngang bẹp trên sàn sau <= 1.15s, tự động bàn giao chiều cao đứng gốc!
        """
        bbox = p.bbox_xyxy  # type: ignore
        kps = p.keypoints_xyc  # type: ignore
        w_n, h_n, ar_n = bbox_aspect_ratio(bbox, kps, self._kp_conf)
        if ar_n < 1.32:
            return False
        cx_n = 0.5 * (float(bbox[0]) + float(bbox[2]))
        cy_n = 0.5 * (float(bbox[1]) + float(bbox[3]))
        up_n = weighted_joint_center(kps, UPPER_BODY_INDICES, self._kp_conf)
        hip_n = weighted_joint_center(kps, HIP_INDICES, self._kp_conf)
        sh_n = weighted_joint_center(kps, SHOULDER_INDICES, self._kp_conf) or weighted_joint_center(kps, (COCO_NOSE,), self._kp_conf)
        low_n = hip_n or (cx_n, 0.85 * float(bbox[3]) + 0.15 * float(bbox[1]))
        if is_person_resting_in_bed(low_n, up_n or (cx_n, cy_n), bed_polys_px):
            return False
        ang_n = torso_inclination_deg(sh_n, hip_n) if (sh_n is not None and hip_n is not None) else 78.0
        if ang_n < 56.0:
            return False
        uy_n = up_n[1] if up_n is not None else float(bbox[1])

        best_tid = None
        best_dist = 1e9
        for old_tid, old_m in self._tracks.items():
            if old_tid == mem.track_id or old_tid in seen_tids or old_tid in self._fallen_ids:
                continue
            gap_t = now - old_m.last_seen_sec
            if (not old_m.human_verified) or old_m.upright_samples < 3 or gap_t <= 0.0 or gap_t > 1.15:
                continue
            if old_m.last_in_bed:
                continue
            dist = math.hypot(cx_n - old_m.last_cx, cy_n - old_m.last_cy)
            h_ref = max(old_m.h_upright_ref, 60.0)
            drop_ok = (uy_n - old_m.uy_upright_ref) >= 0.36 * h_ref
            h_collapse_ok = h_n <= 0.62 * h_ref
            if dist <= max(150.0, 1.35 * h_ref) and drop_ok and h_collapse_ok and dist < best_dist:
                best_dist = dist
                best_tid = old_tid

        if best_tid is not None:
            old_m = self._tracks[best_tid]
            gap_t = max(0.15, now - old_m.last_seen_sec)
            h_ref = max(old_m.h_upright_ref, 60.0)
            est_vy = (uy_n - (old_m.ema_uy if old_m.ema_uy is not None else old_m.uy_upright_ref)) / (h_ref * gap_t)
            if est_vy < 0.52:
                return False
            self._tracks.pop(best_tid)
            mem.h_upright_ref = old_m.h_upright_ref
            mem.uy_upright_ref = old_m.uy_upright_ref
            mem.area_upright_ref = old_m.area_upright_ref
            mem.upright_samples = max(5, old_m.upright_samples)
            mem.human_verified = True
            mem.last_impact_sec = now
            mem.impact_peak_vy = float(est_vy)
            mem.impact_cx = cx_n
            mem.impact_cy = cy_n
            mem.floor_pinned = True
            mem.state = PostureState.LYING_VERIFY
            mem.lying_start_sec = now
            mem.lying_accum_sec = min(0.35, 0.5 * gap_t)
            return True
        return False

    def step(
        self,
        tracked_people: Sequence[object],
        now_sec: float,
        frame_size: Tuple[int, int] = (640, 480),
        cam_shift_xy: Tuple[float, float] = (0.0, 0.0),
        is_camera_panning: bool = False,
        tcn_soft_veto_probs: Optional[Dict[int, float]] = None,
    ) -> FrameAIDecision:
        self._apply_camera_ego_shift(cam_shift_xy[0], cam_shift_xy[1])
        bed_polys_px = resolve_bed_polygons_px(self._cfg.bed_exclusion_polygons, frame_size)

        had_fallen_before = len(self._fallen_ids) > 0
        new_fall_confirmed = False
        any_lying = False
        persons_out = {}  # type: Dict[int, PersonKinematics]
        seen_tids = set(int(p.track_id) for p in tracked_people)  # type: ignore

        for p in tracked_people:
            tid = int(p.track_id)  # type: ignore
            if tid not in self._tracks:
                self._tracks[tid] = _TrackMemory(
                    track_id=tid,
                    max_hist=self._cfg.history_max_frames,
                    first_seen_sec=now_sec,
                    last_seen_sec=now_sec,
                )
                if not self._try_handover_anchor(self._tracks[tid], p.bbox_xyxy, now_sec, seen_tids):  # type: ignore
                    self._try_handover_recent_upright_collapse(self._tracks[tid], p, now_sec, bed_polys_px, seen_tids)
            elif self._tracks[tid].state == PostureState.STANDING_OR_SITTING and self._tracks[tid].upright_samples == 0:
                # Chỉ bàn giao neo va chạm đã xác nhận nếu ID mới từng xuất hiện thoáng trước khi ID cũ biến mất
                self._try_handover_anchor(self._tracks[tid], p.bbox_xyxy, now_sec, seen_tids)  # type: ignore

            mem = self._tracks[tid]
            mem.last_seen_sec = now_sec
            pk, just_fell = self._update_person(
                mem, p, now_sec, bed_polys_px, frame_size, is_camera_panning, tcn_soft_veto_probs
            )
            persons_out[tid] = pk
            if pk.state in (PostureState.LYING_VERIFY, PostureState.FALLEN_CONFIRMED):
                any_lying = True
            if just_fell:
                new_fall_confirmed = True

        # Giải phóng Zombie Fallen-ID an toàn (chống tắt nhầm khi người nhà Caregiver đi tới che khuất)
        for p in tracked_people:
            tid_p = int(p.track_id)  # type: ignore
            mem_p = self._tracks.get(tid_p)
            if mem_p is None or mem_p.up_start_sec is None:
                continue
            if (now_sec - mem_p.up_start_sec) >= self._cfg.t_up_sec - 1e-6:
                for f_tid in list(self._fallen_ids):
                    if f_tid == tid_p or f_tid in seen_tids:
                        continue
                    f_mem = self._tracks.get(f_tid)
                    f_last_seen = f_mem.last_seen_sec if f_mem is not None else 0.0
                    if mem_p.first_seen_sec < (f_last_seen - 0.30):
                        continue
                    f_cx, f_cy, f_sc = self._fallen_zones.get(f_tid, (mem_p.last_cx, mem_p.last_cy, 150.0))
                    if math.hypot(mem_p.last_cx - f_cx, mem_p.last_cy - f_cy) <= max(140.0, 1.5 * f_sc):
                        self._fallen_ids.discard(f_tid)
                        self._fallen_zones.pop(f_tid, None)
                        self._tracks.pop(f_tid, None)

        # Chỉ giữ dung sai nhấp nháy detector ngắn (<= lying_grace_sec = 0.50s) khi ĐÃ ở LYING_VERIFY
        # và thấy rõ đang nằm sàn (last_collapsed=True); tuyệt đối không đoán mò báo ngã khi mất hình sau bàn ghế!
        flicker_hold = min(max(float(self._cfg.lying_grace_sec), 0.35), 0.55)
        for tid, mem in list(self._tracks.items()):
            if tid in seen_tids:
                continue
            gap = now_sec - mem.last_seen_sec
            if (
                not is_camera_panning
                and not mem.last_in_bed
                and not mem.last_border_exiting
                and mem.last_collapsed
                and gap <= flicker_hold
                and mem.state == PostureState.LYING_VERIFY
            ):
                any_lying = True
                dt_flicker = max(0.0, min(0.20, now_sec - (mem.prev_step_sec if mem.prev_step_sec is not None else mem.last_seen_sec)))
                mem.prev_step_sec = now_sec
                mem.lying_accum_sec += dt_flicker
                req_t = (1.15 * self._cfg.t_lie_sec) if mem.syncope_slump_active else self._cfg.t_lie_sec
                if mem.lying_accum_sec >= req_t - 1e-6:
                    mem.state = PostureState.FALLEN_CONFIRMED
                    if tid not in self._fallen_ids:
                        self._fallen_ids.add(tid)
                        self._fallen_zones[tid] = (mem.last_cx, mem.last_cy, mem.last_scale)
                        new_fall_confirmed = True

            if tid in self._fallen_ids and gap > self._zombie_timeout:
                # Chỉ giải phóng ID đã ngã khi mất dấu lâu NẾU trong phòng thực sự có người mới đứng thẳng đủ T_UP
                # (ví dụ nạn nhân bò ra góc khác rồi đứng dậy); tuyệt đối KHÔNG tự phát PERSON_UP khi phòng tối mất dấu!
                has_new_upright = False
                for st_tid in seen_tids:
                    if st_tid in self._fallen_ids:
                        continue
                    st_m = self._tracks.get(st_tid)
                    if (
                        st_m is not None
                        and st_m.human_verified
                        and st_m.first_seen_sec >= (mem.last_seen_sec - 0.30)
                        and st_m.up_start_sec is not None
                        and (now_sec - st_m.up_start_sec) >= (self._cfg.t_up_sec - 1e-6)
                    ):
                        has_new_upright = True
                        break
                if has_new_upright:
                    self._fallen_ids.discard(tid)
                    self._fallen_zones.pop(tid, None)
                    self._tracks.pop(tid, None)

        self._anchors = [a for a in self._anchors if (now_sec - a.last_seen_sec) <= 3.5 and (now_sec - a.impact_sec) <= 6.5]
        for tid in [
            k for k, m in self._tracks.items()
            if (now_sec - m.last_seen_sec) > self._cfg.track_stale_timeout_sec and k not in self._fallen_ids
        ]:
            self._tracks.pop(tid, None)

        if new_fall_confirmed:
            cmd = self._spi.cmd_fall_confirmed
            arg = min(15, len(self._fallen_ids))
            name = "FALL_CONFIRMED"
        elif had_fallen_before and len(self._fallen_ids) == 0:
            cmd = self._spi.cmd_person_up
            arg = 0
            name = "PERSON_UP"
        else:
            cmd = self._spi.cmd_heartbeat
            name = "HEARTBEAT"
            if not tracked_people and not any_lying and not self._fallen_ids:
                arg = 0
            elif any_lying or self._fallen_ids:
                arg = 2
            else:
                arg = 1

        return FrameAIDecision(
            cmd_byte=cmd,
            arg_byte=arg,
            cmd_name=name,
            active_fallen_ids=sorted(self._fallen_ids),
            persons=persons_out,
            timestamp_sec=now_sec,
        )

    def _update_person(
        self,
        mem: _TrackMemory,
        p: object,
        now: float,
        bed_polys_px: Tuple[Tuple[Tuple[float, float], ...], ...],
        frame_size: Tuple[int, int],
        is_camera_panning: bool,
        tcn_soft_veto_probs: Optional[Dict[int, float]] = None,
    ) -> Tuple[PersonKinematics, bool]:
        kps = p.keypoints_xyc  # type: ignore
        bbox = p.bbox_xyxy  # type: ignore
        det_conf = float(p.det_conf)  # type: ignore
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))

        n_valid_kp = int(np.sum(kps[:, 2] >= self._kp_conf))
        if (det_conf >= 0.40 and n_valid_kp >= 4) or (det_conf >= 0.24 and n_valid_kp >= 6):
            mem.human_verified = True

        sh_conf = group_max_confidence(kps, SHOULDER_INDICES)
        hip_conf = group_max_confidence(kps, HIP_INDICES)
        ankle_conf = group_max_confidence(kps, (COCO_L_ANKLE, COCO_R_ANKLE))
        sh_xy = weighted_joint_center(kps, SHOULDER_INDICES, self._kp_conf) or weighted_joint_center(kps, (COCO_NOSE,), self._kp_conf)
        hip_xy = weighted_joint_center(kps, HIP_INDICES, self._kp_conf)
        lower_fallback_xy = hip_xy or weighted_joint_center(
            kps, (COCO_L_KNEE, COCO_R_KNEE, COCO_L_ANKLE, COCO_R_ANKLE), self._kp_conf
        )
        up_xy = weighted_joint_center(kps, UPPER_BODY_INDICES, self._kp_conf)

        w_box, h_box, ar = bbox_aspect_ratio(bbox, kps, self._kp_conf)
        elong = max(w_box, h_box) / max(min(w_box, h_box), 1.0)
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])

        # Kiểm tra cắt biên dưới khung hình & đi khuất thực sự ra ngoài mép ảnh (không chặn người nằm sàn tiền cảnh!)
        bottom_clipped = float(bbox[3]) >= (0.965 * float(fh))
        border_exiting = (
            (float(bbox[0]) <= 0.015 * float(fw) and ar < 1.20)
            or (float(bbox[2]) >= 0.985 * float(fw) and ar < 1.20)
            or (bottom_clipped and float(bbox[1]) >= 0.86 * float(fh) and ar < 1.35)
        )

        if sh_xy is not None and lower_fallback_xy is not None:
            angle = torso_inclination_deg(sh_xy, lower_fallback_xy)
        elif ar >= 1.30:
            angle = 78.0
        else:
            angle = 0.0

        confident_spine = (sh_xy is not None) and (hip_xy is not None) and (sh_conf >= 0.45) and (hip_conf >= 0.45)
        spine_dy_raw = float(hip_xy[1] - sh_xy[1]) if (sh_xy is not None and hip_xy is not None) else 0.0
        confident_upright_spine = (
            confident_spine
            and (angle <= 36.0)
            and (mem.upright_samples < 2 or (spine_dy_raw / max(mem.h_upright_ref, 80.0)) >= 0.15)
        )
        # Chiều dài giải phẫu cột sống (vai -> hông ≈ 32..35% chiều cao đứng), bất biến khi bàn ghế che khuất đôi chân!
        spine_len_px = math.hypot(hip_xy[0] - sh_xy[0], hip_xy[1] - sh_xy[1]) if confident_spine else 0.0
        est_full_stature = max(h_box, 2.20 * spine_len_px if (confident_upright_spine and spine_len_px >= 24.0) else 0.0)

        raw_ux = up_xy[0] if up_xy is not None else cx
        raw_uy = up_xy[1] if up_xy is not None else float(bbox[1])

        reacquired_after_gap = (mem.prev_det_sec > -900.0) and ((now - mem.prev_det_sec) > 0.12)
        mem.prev_det_sec = now

        if mem.ema_ux is None or reacquired_after_gap:
            mem.ema_ux = raw_ux if mem.ema_ux is None else (0.50 * raw_ux + 0.50 * mem.ema_ux)
            mem.ema_uy = raw_uy if mem.ema_uy is None else (0.50 * raw_uy + 0.50 * mem.ema_uy)
        else:
            mem.ema_ux = 0.85 * raw_ux + 0.15 * mem.ema_ux
            mem.ema_uy = 0.85 * raw_uy + 0.15 * mem.ema_uy

        diag = max(36.0, math.hypot(w_box, h_box))
        if mem.ema_cx is None or mem.ema_cy is None or reacquired_after_gap:
            core_shift = 0.0
            mem.ema_cx = cx
            mem.ema_cy = cy
            kp_energy = 0.0
            mem.prev_kps = kps.copy()
        else:
            core_shift = math.hypot(cx - mem.ema_cx, cy - mem.ema_cy) / diag
            mem.ema_cx = 0.65 * cx + 0.35 * mem.ema_cx
            mem.ema_cy = 0.65 * cy + 0.35 * mem.ema_cy
            kp_energy = normalized_motion_energy(mem.prev_kps, kps, bbox, self._kp_conf)
            mem.prev_kps = kps.copy()

        still_metric = min(kp_energy, 0.85 * core_shift + 0.15 * kp_energy)

        # Tư thế đứng/ngồi thẳng chuẩn góc lắp tường/góc phòng (12°..48°):
        # Tách riêng việc ghi nhận lịch sử đứng thẳng (upright_time_hist - kể cả khi đi sát tiền cảnh chạm biên dưới!)
        # khỏi việc cập nhật chiều cao chuẩn đứng (h_upright_ref - dùng est_full_stature bất biến che khuất chân!).
        is_front_upright = (angle <= self._cfg.torso_angle_up_deg) and (ar <= self._cfg.aspect_ratio_up)
        cand_hr = est_full_stature / max(mem.h_upright_ref, 45.0) if mem.upright_samples > 0 else 1.0
        cand_udrop = (mem.ema_uy - mem.uy_upright_ref) / max(mem.h_upright_ref, 60.0) if mem.upright_samples > 0 else 0.0
        can_update_standing_ref = (not bottom_clipped or mem.upright_samples == 0) and (
            (mem.upright_samples < 2) or (cand_hr >= 0.86 and cand_udrop <= 0.16)
        )

        if (is_front_upright or (confident_upright_spine and ar <= 1.15)) and est_full_stature >= 45.0:
            if is_front_upright and can_update_standing_ref:
                if mem.upright_samples == 0:
                    mem.h_upright_ref = est_full_stature
                    mem.uy_upright_ref = mem.ema_uy
                    mem.area_upright_ref = max(1200.0, w_box * est_full_stature)
                else:
                    mem.h_upright_ref = 0.88 * mem.h_upright_ref + 0.12 * est_full_stature
                    mem.uy_upright_ref = 0.88 * mem.uy_upright_ref + 0.12 * mem.ema_uy
                    mem.area_upright_ref = 0.88 * mem.area_upright_ref + 0.12 * max(1200.0, w_box * est_full_stature)
                mem.upright_samples += 1
            # Luôn duy trì dấu thời gian đứng thẳng kể cả khi đi lại tiền cảnh chạm mép dưới hoặc đứng sau bàn!
            mem.upright_time_hist.append(now)

        body_scale = max(w_box, h_box, 2.20 * spine_len_px, 0.80 * mem.h_upright_ref if mem.upright_samples > 0 else 0.0)
        h_ratio = h_box / max(mem.h_upright_ref, 45.0) if mem.upright_samples > 0 else 1.0
        area_ratio = (w_box * h_box) / max(mem.area_upright_ref, 1200.0)
        upper_drop_ratio = (mem.ema_uy - mem.uy_upright_ref) / max(mem.h_upright_ref, 60.0) if mem.upright_samples > 0 else 0.0
        spine_dy_ratio = (float(hip_xy[1] - sh_xy[1]) / max(mem.h_upright_ref, 80.0)) if (sh_xy is not None and hip_xy is not None) else 0.0

        mem.upper_x_hist.append(mem.ema_ux)
        mem.upper_y_hist.append(mem.ema_uy)
        mem.bbox_h_hist.append(body_scale)
        mem.angle_hist.append(angle)
        mem.elong_hist.append(elong)
        mem.time_hist.append(now)

        vy_raw = normalized_drop_velocity(
            list(mem.upper_y_hist), list(mem.bbox_h_hist), list(mem.time_hist), self._cfg.drop_velocity_window_frames
        )
        if len(mem.time_hist) >= 8:
            vy_raw = max(
                vy_raw,
                normalized_drop_velocity(list(mem.upper_y_hist), list(mem.bbox_h_hist), list(mem.time_hist), min(8, len(mem.time_hist) - 1)),
            )
        # Khi camera đang xoay PTZ (đã bù dịch chuyển nền dx_bg/dy_bg), trừ vùng chết nhiễu dòng quang 0.24 thay vì khóa mù vy=0!
        if is_camera_panning:
            vy = max(0.0, vy_raw - 0.24) if vy_raw >= 0.0 else min(0.0, vy_raw + 0.24)
        else:
            vy = vy_raw
        mem.vy_hist.append(vy)

        # Độ sụt và đỉnh vận tốc trong cửa sổ trượt 3.2s gần nhất (phục vụ Syncope có giới hạn thời gian)
        drop_3s = 0.0
        peak_vy_3s = vy
        t_list = list(mem.time_hist)
        uy_list = list(mem.upper_y_hist)
        vy_list = list(mem.vy_hist)
        for j in range(len(t_list) - 1, -1, -1):
            if (now - t_list[j]) > 3.2:
                break
            drop_3s = max(drop_3s, (mem.ema_uy - uy_list[j]) / max(mem.h_upright_ref, 60.0))
            peak_vy_3s = max(peak_vy_3s, vy_list[j])

        v_radial = abs(vy)
        elong_rate = 0.0
        if len(mem.time_hist) >= 5:
            lb = min(5, len(mem.time_hist) - 1)
            dt_r = float(mem.time_hist[-1] - mem.time_hist[-1 - lb])
            if dt_r > 1e-4:
                sc_r = max(float(max(list(mem.bbox_h_hist)[-1 - lb :])), 40.0)
                dx_r = float(mem.upper_x_hist[-1] - mem.upper_x_hist[-1 - lb])
                dy_r = float(mem.upper_y_hist[-1] - mem.upper_y_hist[-1 - lb])
                v_radial = math.hypot(dx_r, dy_r) / (sc_r * dt_r)
                elong_rate = float(mem.elong_hist[-1] - mem.elong_hist[-1 - lb]) / dt_r

        ang_rate = 0.0
        if len(mem.angle_hist) >= 2:
            lb = min(self._cfg.drop_velocity_window_frames, len(mem.angle_hist) - 1)
            dt = float(mem.time_hist[-1] - mem.time_hist[-1 - lb])
            if dt > 1e-4:
                ang_rate = float((mem.angle_hist[-1] - mem.angle_hist[-1 - lb]) / dt)

        roi_lower_pt = lower_fallback_xy or (cx, 0.85 * float(bbox[3]) + 0.15 * float(bbox[1]))
        roi_upper_pt = up_xy or (cx, cy)
        in_bed = is_person_resting_in_bed(roi_lower_pt, roi_upper_pt, bed_polys_px)

        had_recent_upright = (mem.upright_samples == 0) or (
            len(mem.upright_time_hist) > 0 and (now - mem.upright_time_hist[-1]) <= 2.50
        ) or (mem.sitting_pause_accum > 0.0)
        dt_step = max(0.0, min(0.5, now - mem.prev_step_sec)) if mem.prev_step_sec is not None else (1.0 / 15.0)
        mem.prev_step_sec = now

        # Theo dõi pha ngồi nghỉ trung gian (Sit -> Pause >= 0.65s -> Recline trên ghế/sofa không khoanh ROI)
        if ar < 1.08 and 0.46 <= h_ratio <= 0.86 and upper_drop_ratio >= 0.16 and abs(vy) < 0.38:
            mem.sitting_pause_accum = min(3.0, mem.sitting_pause_accum + dt_step)
            if mem.sitting_pause_accum >= 0.65 and mem.state == PostureState.FALL_IMPACT:
                mem.state = PostureState.STANDING_OR_SITTING
                mem.last_impact_sec = -999.0
        elif is_front_upright and h_ratio >= 0.88 and upper_drop_ratio < 0.15:
            mem.sitting_pause_accum = 0.0

        # Tập trung tối ưu sâu cho các kịch bản ngã phổ biến trong phòng (12°..48°):
        # 1. Ngã trượt/vấp nhanh (vy >= v_fall_thresh)
        # 2. Ngã đổ trục lưng (omega_fall + vy)
        # 3. Ngã khuỵu gối / ngã từ ghế / ngã nghiêng-ngửa tốc độ vừa (vy >= 0.56 kèm sập độ cao & đổ ngang, không qua ngồi nghỉ!)
        # 4. Ngã sập dọc trục quang học (axial buckle drop)
        is_axial_buckle_drop = (not is_camera_panning) and vy >= 0.78 and upper_drop_ratio >= 0.36 and h_ratio <= 0.62
        is_crumple_or_chair_fall = (
            (not is_camera_panning)
            and mem.sitting_pause_accum < 0.65
            and vy >= 0.56
            and upper_drop_ratio >= 0.35
            and h_ratio <= 0.66
            and (angle >= 50.0 or ar >= 1.22)
        )
        is_rapid_collapse = (
            (vy >= self._cfg.v_fall_thresh)
            or (ang_rate >= self._cfg.omega_fall_deg_per_sec and vy >= 0.50 * self._cfg.v_fall_thresh)
            or (ang_rate >= 58.0 and vy >= 0.54 * self._cfg.v_fall_thresh and angle >= 52.0)
            or is_crumple_or_chair_fall
            or is_axial_buckle_drop
        )

        # Phủ quyết ngồi/đứng thẳng lưng khi bị cắt cụt chân ngay sát mép dưới khung hình (bottom_clipped)!
        veto_upright_sitting = (
            confident_upright_spine
            and bottom_clipped
            and (spine_dy_ratio >= 0.18)
            and (h_ratio > 0.40)
            and (ar < 1.68)
            and (upper_drop_ratio < 0.78)
        )

        lower_occluded = lower_fallback_xy is None
        if mem.human_verified and (not in_bed) and is_rapid_collapse and had_recent_upright:
            mem.last_impact_sec = now
            mem.impact_peak_vy = max(mem.impact_peak_vy if mem.state != PostureState.STANDING_OR_SITTING else 0.0, vy, peak_vy_3s)
            mem.syncope_slump_active = False
            mem.sitting_pause_accum = 0.0
            mem.impact_cx = cx
            mem.impact_cy = cy
            mem.floor_pinned = False

        # Pathway B: Ngã tụt huyết áp / trượt tường / lăn chéo xuống sàn phòng 16:9 (ar >= 1.24 bắt cả góc nằm chéo 35°..55°)
        # Cho phép ca nằm ngang dẹt hoàn toàn trên sàn tiền cảnh chạm mép dưới (ar>=1.95, ang>=72°, hr<=0.54, peak_vy>=0.65)
        is_syncope_floor_collapse = (
            mem.human_verified
            and (not is_camera_panning)
            and (not in_bed)
            and (
                (not bottom_clipped)
                or (ar >= 1.95 and angle >= 72.0 and h_ratio <= 0.54 and drop_3s >= 0.55 and peak_vy_3s >= 0.65)
            )
            and (not confident_upright_spine)
            and mem.upright_samples >= 2
            and mem.sitting_pause_accum < 0.65
            and (drop_3s >= 0.36 or upper_drop_ratio >= 0.40)
            and (peak_vy_3s >= 0.24 or vy >= 0.24)
            and angle >= 58.0
            and ar >= 1.24
            and h_ratio <= 0.64
            and still_metric <= 0.055
        )
        if is_syncope_floor_collapse and (now - mem.last_impact_sec) > self._cfg.impact_memory_sec:
            mem.last_impact_sec = now
            mem.impact_peak_vy = max(vy, peak_vy_3s)
            mem.syncope_slump_active = True
            mem.impact_cx = cx
            mem.impact_cy = cy
            mem.floor_pinned = True

        recent_impact = (now - mem.last_impact_sec) <= max(self._cfg.impact_memory_sec, 2.2)
        req_t_lie = (1.15 * self._cfg.t_lie_sec) if mem.syncope_slump_active else self._cfg.t_lie_sec

        # Ngã dọc trục quang học (toàn thân trong ảnh) hoặc ngã gập người tiền cảnh sau va chạm mạnh
        upright_behind_table = confident_upright_spine and (spine_dy_ratio >= 0.16)
        is_axial_foreshortened_lying = (
            recent_impact
            and (not border_exiting)
            and h_ratio <= 0.58
            and (
                (
                    (not bottom_clipped)
                    and upper_drop_ratio >= 0.38
                    and 0.80 <= ar <= 1.26
                    and (angle >= 20.0 or spine_dy_ratio < 0.16)
                )
                or (
                    bottom_clipped
                    and (not confident_upright_spine)
                    and (not upright_behind_table)
                    and h_ratio <= 0.54
                    and upper_drop_ratio >= 0.35
                    and 0.68 <= ar <= 1.32
                    and (angle >= 45.0 or (h_ratio <= 0.42 and ar >= 1.15 and angle >= 38.0))
                )
            )
        )

        is_perspective_forward_collapse = (
            recent_impact
            and mem.impact_peak_vy >= 1.05
            and (not border_exiting)
            and (not confident_upright_spine)
            and upper_drop_ratio >= 0.78
            and (ar >= 1.25 or angle >= 105.0)
        )

        if veto_upright_sitting:
            is_lying = False
        else:
            is_lying = (
                (angle >= self._cfg.torso_angle_lying_deg and ar >= self._cfg.aspect_ratio_lying)
                or (ar >= 1.32 and h_ratio <= 0.78 and (not upright_behind_table))
                or (angle >= 58.0 and h_ratio <= 0.76 and ar >= 0.90 and (not bottom_clipped or ar >= 1.12))
                or is_axial_foreshortened_lying
                or is_perspective_forward_collapse
                or (lower_occluded and recent_impact and (not border_exiting) and (not upright_behind_table) and upper_drop_ratio >= 0.34 and h_ratio <= 0.68)
            )

        # Ở sát mép dưới khung hình, khớp cổ chân có thể ẩn/hiện giữa hai frame trong khi thân trên vẫn nằm yên tại chỗ;
        # giữ trạng thái nằm đã xác thực chừng nào hộp bao hiện tại còn chồng lấp >= 65% IoU với hộp bao nằm trước đó.
        if mem.state != PostureState.LYING_VERIFY:
            mem.verified_floor_bbox = None
        if is_lying and bottom_clipped and mem.verified_floor_bbox is None:
            mem.verified_floor_bbox = tuple(bbox)
        if (not is_lying and mem.state == PostureState.LYING_VERIFY
                and mem.verified_floor_bbox is not None and bottom_clipped
                and not (is_camera_panning or in_bed or border_exiting or veto_upright_sitting)
                and h_ratio <= 0.65 and upper_drop_ratio >= 0.35 and still_metric <= 0.065):
            x1, y1, x2, y2 = mem.verified_floor_bbox
            overlap = (max(0., min(x2, bbox[2]) - max(x1, bbox[0]))
                       * max(0., min(y2, bbox[3]) - max(y1, bbox[1])))
            union = ((x2 - x1) * (y2 - y1)
                     + (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) - overlap)
            is_lying = overlap >= 0.65 * max(1., union)

        if is_lying and (not mem.floor_pinned) and (now - mem.last_impact_sec) >= 0.25:
            mem.impact_cx = cx
            mem.impact_cy = cy
            mem.floor_pinned = True

        pinned_near_impact = math.hypot(cx - mem.impact_cx, cy - mem.impact_cy) <= 0.72 * max(body_scale, 85.0)
        if is_lying:
            mem.lying_uy_win.append(mem.ema_uy)
        else:
            mem.lying_uy_win.clear()

        uy_osc_ratio = 0.0
        if len(mem.lying_uy_win) >= 6:
            uy_osc_ratio = (max(mem.lying_uy_win) - min(mem.lying_uy_win)) / max(mem.h_upright_ref, 60.0)

        # Kiểm tra giải phẫu chống tay plank / chống đẩy chuẩn hóa theo chiều cao đứng (h_upright_ref):
        # Chỉ kích hoạt khi duy trì chống tay nâng vai >= 1.05s (vượt hẳn pha chống tay phản xạ 0.5..0.8s khi ngã thật!)
        plank_now = (ar >= 1.12) and is_plank_arm_propped(kps, bbox, mem.h_upright_ref, conf_min=0.28)
        flat_unpropped_floor = (not plank_now) and (ar >= 1.95) and (h_ratio <= 0.48) and (still_metric <= 0.045) and (uy_osc_ratio < 0.10)
        if plank_now:
            mem.plank_prop_accum = min(4.0, mem.plank_prop_accum + dt_step)
        elif flat_unpropped_floor:
            mem.plank_prop_accum = max(0.0, mem.plank_prop_accum - 2.60 * dt_step)
        else:
            mem.plank_prop_accum = max(0.0, mem.plank_prop_accum - 0.80 * dt_step)
        is_plank_propped = (
            (mem.plank_prop_accum >= 1.05)
            and (not flat_unpropped_floor)
            and (mem.impact_peak_vy < 1.15 or mem.upright_samples == 0)
        )

        # Chống đẩy thực tế: bắt nhịp đẩy thân trên NGƯỢC LÊN (vy <= -0.20) sau 0.45s đầu hoặc tư thế chống tay plank
        is_upward_pushup_stroke = (
            mem.lying_start_sec is not None
            and (now - mem.lying_start_sec) > 0.45
            and mem.impact_peak_vy < 0.95
            and vy <= -0.20
            and ar >= 1.12
        )
        is_rhythmic_pushup = ((uy_osc_ratio >= 0.16) and (still_metric > 0.065)) or is_upward_pushup_stroke or is_plank_propped

        if mem.syncope_slump_active:
            is_still = pinned_near_impact and (not is_rhythmic_pushup) and (still_metric <= 0.065)
        else:
            is_still = (not is_rhythmic_pushup) and (
                (still_metric <= max(self._cfg.immobility_eps, 0.060))
                or (pinned_near_impact and core_shift <= 0.065 and still_metric <= 0.11)
            )

        # Chỉ công nhận đứng dậy hồi phục khi cột sống thực sự đáng tin cậy hoặc hộp bao đã cao thẳng rõ rệt
        is_recovered_upright = (
            (is_front_upright and (confident_spine or h_ratio >= 0.80))
            or (
                confident_spine
                and angle <= self._cfg.torso_angle_up_deg
                and mem.upright_samples > 0
                and h_ratio >= 0.74
                and ar <= 0.96
                and upper_drop_ratio < 0.24
            )
        )
        if is_recovered_upright:
            if mem.up_start_sec is None:
                mem.up_start_sec = now
        else:
            if mem.state != PostureState.FALLEN_CONFIRMED:
                mem.up_start_sec = None

        mem.last_bbox = bbox
        mem.last_cx = cx
        mem.last_cy = cy
        mem.last_scale = body_scale
        mem.last_collapsed = is_lying
        mem.last_in_bed = in_bed
        mem.last_border_exiting = border_exiting

        just_fell = False
        tid_int = int(p.track_id)  # type: ignore

        if mem.state == PostureState.STANDING_OR_SITTING:
            mem.lying_accum_sec = 0.0
            if recent_impact and (not in_bed):
                mem.boot_flat_still_accum = 0.0
                mem.state = PostureState.FALL_IMPACT
                if is_lying:
                    mem.state = PostureState.LYING_VERIFY
                    mem.lying_start_sec = now
                    mem.lying_accum_sec = dt_step
            elif (
                mem.human_verified
                and mem.upright_samples == 0
                and (not in_bed)
                and (not bottom_clipped)
                and (not border_exiting)
                and (not is_camera_panning)
                and (not is_plank_propped)
                and (not plank_now)
                and angle >= 68.0
                and ar >= 1.65
                and still_metric <= 0.035
            ):
                # Khôi phục sau mất điện (Mục 8.3 SPEC): Jetson bật lại thấy nạn nhân đã nằm bất động phẳng trên sàn >= 2*T_LIE
                mem.boot_flat_still_accum += dt_step
                if mem.boot_flat_still_accum >= (2.0 * self._cfg.t_lie_sec) - 1e-6:
                    mem.state = PostureState.FALLEN_CONFIRMED
                    mem.lying_accum_sec = self._cfg.t_lie_sec
                    if tid_int not in self._fallen_ids:
                        self._fallen_ids.add(tid_int)
                        self._fallen_zones[tid_int] = (cx, cy, body_scale)
                        just_fell = True
            else:
                mem.boot_flat_still_accum = max(0.0, mem.boot_flat_still_accum - 0.5 * dt_step)

        elif mem.state == PostureState.FALL_IMPACT:
            if is_lying and (not in_bed):
                mem.state = PostureState.LYING_VERIFY
                mem.lying_start_sec = now
                mem.lying_accum_sec = dt_step
            elif (not recent_impact) or in_bed:
                mem.state = PostureState.STANDING_OR_SITTING
                mem.lying_start_sec = None
                mem.lying_accum_sec = 0.0
                mem.impact_peak_vy = 0.0

        elif mem.state == PostureState.LYING_VERIFY:
            if in_bed or is_recovered_upright:
                mem.state = PostureState.STANDING_OR_SITTING
                mem.lying_start_sec = None
                mem.lying_accum_sec = 0.0
                mem.not_lying_since_sec = None
                mem.impact_peak_vy = 0.0
            elif not is_lying:
                if mem.not_lying_since_sec is None:
                    mem.not_lying_since_sec = now
                if (now - mem.not_lying_since_sec) > max(self._cfg.lying_grace_sec, 0.45):
                    mem.state = PostureState.STANDING_OR_SITTING
                    mem.lying_start_sec = None
                    mem.lying_accum_sec = 0.0
                    mem.not_lying_since_sec = None
                    mem.impact_peak_vy = 0.0
            else:
                mem.not_lying_since_sec = None
                if mem.lying_start_sec is None:
                    mem.lying_start_sec = now
                if is_still:
                    mem.lying_accum_sec += dt_step
                elif is_rhythmic_pushup:
                    mem.lying_accum_sec = max(0.0, mem.lying_accum_sec - (2.40 if is_upward_pushup_stroke else 1.35) * dt_step)
                elif pinned_near_impact and (now - mem.lying_start_sec) <= 0.45 and still_metric <= 0.15:
                    # Pha lắng quán tính 0.45s đầu ngay khi vừa đập lưng xuống sàn: cộng 0.5x thay vì trừ giờ nằm!
                    mem.lying_accum_sec += 0.50 * dt_step
                else:
                    mem.lying_accum_sec = max(0.0, mem.lying_accum_sec - 0.35 * dt_step)
                if mem.lying_accum_sec >= req_t_lie - 1e-6:
                    tcn_p_tid = (
                        float(tcn_soft_veto_probs[tid_int])
                        if (tcn_soft_veto_probs is not None and tid_int in tcn_soft_veto_probs)
                        else None
                    )
                    clear_flat_floor_fall = (
                        (not mem.syncope_slump_active)
                        and ar >= 1.75
                        and angle >= 70.0
                        and h_ratio <= 0.48
                        and mem.impact_peak_vy >= 0.72
                        and mem.upright_samples >= 2
                    )
                    soft_slump_vetoed = (
                        tcn_p_tid is not None
                        and (not clear_flat_floor_fall)
                        and (
                            (mem.syncope_slump_active and mem.impact_peak_vy < 0.72 and tcn_p_tid < 0.30)
                            or (mem.impact_peak_vy < self._cfg.v_fall_thresh and tcn_p_tid < 0.18)
                            or (mem.upright_samples == 0 and tcn_p_tid < 0.25)
                        )
                    )
                    if soft_slump_vetoed:
                        mem.lying_accum_sec = req_t_lie
                    else:
                        mem.state = PostureState.FALLEN_CONFIRMED
                        mem.up_start_sec = None
                        if tid_int not in self._fallen_ids:
                            self._fallen_ids.add(tid_int)
                            self._fallen_zones[tid_int] = (cx, cy, body_scale)
                            just_fell = True

        elif mem.state == PostureState.FALLEN_CONFIRMED:
            self._fallen_zones[tid_int] = (cx, cy, body_scale)
            if is_recovered_upright:
                if mem.up_start_sec is None:
                    mem.up_start_sec = now
                if (now - mem.up_start_sec) >= self._cfg.t_up_sec - 1e-6:
                    mem.state = PostureState.STANDING_OR_SITTING
                    mem.lying_start_sec = None
                    mem.lying_accum_sec = 0.0
                    mem.up_start_sec = None
                    mem.syncope_slump_active = False
                    mem.floor_pinned = False
                    mem.last_impact_sec = -999.0
                    mem.impact_peak_vy = 0.0
                    mem.plank_prop_accum = 0.0
                    self._fallen_ids.discard(tid_int)
                    self._fallen_zones.pop(tid_int, None)
            else:
                mem.up_start_sec = None

        if mem.state in (PostureState.FALL_IMPACT, PostureState.LYING_VERIFY) and (not in_bed) and (not border_exiting):
            self._anchors = [a for a in self._anchors if a.source_tid != tid_int]
            self._anchors.append(
                _ImpactAnchor(
                    source_tid=tid_int,
                    cx=cx,
                    cy=cy,
                    body_scale=body_scale,
                    h_upright_ref=mem.h_upright_ref,
                    uy_upright_ref=mem.uy_upright_ref,
                    impact_sec=mem.last_impact_sec,
                    lying_start_sec=mem.lying_start_sec,
                    lying_accum_sec=mem.lying_accum_sec,
                    last_seen_sec=now,
                    impact_peak_vy=mem.impact_peak_vy,
                )
            )

        return (
            PersonKinematics(
                track_id=tid_int,
                vy=vy,
                v_radial=v_radial,
                angular_rate=ang_rate,
                torso_angle=angle,
                aspect_ratio=ar,
                height_ratio=h_ratio,
                upper_drop_ratio=upper_drop_ratio,
                motion_energy=still_metric,
                in_bed_roi=in_bed,
                bottom_clipped=bottom_clipped,
                state=mem.state,
                lying_elapsed_sec=mem.lying_accum_sec,
            ),
            just_fell,
        )
