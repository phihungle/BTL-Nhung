#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kết hợp máy trạng thái FSM và mạng 1D-TCN (NumPy) để phát hiện té ngã theo thời gian thực.
Tương thích Python 3.6.9 trên Jetson Nano (không cần PyTorch khi chạy).
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from .config_loader import FallAIConfig
from .fall_fsm import FrameAIDecision, PostureState, SpatiotemporalFallFSM
from .pose_tracker import TrackedPerson
from .temporal_seq_net import OnlineCausalTCNPredictor


class OnlineUnifiedFallEngine(object):
    """Động cơ AI trực tuyến gọn nhẹ cho Jetson Nano 4GB (FSM vật lý + Pure-NumPy 1D-TCN)."""

    def __init__(self, cfg: FallAIConfig, max_cached_tracks: int = 64) -> None:
        self.cfg = cfg
        self.fsm = SpatiotemporalFallFSM(cfg.kinematics, cfg.spi, kp_conf_min=cfg.model.kp_conf_min)
        self._tcn_still_accum = {}  # type: Dict[int, float]
        self._tcn_prev_ts = {}  # type: Dict[int, float]

        tcn_npz = (
            Path(cfg.model.tcn_numpy_weights)
            if cfg.model.tcn_numpy_weights
            else (cfg.workspace_root / "models" / "checkpoints" / "causal_fall_tcn_gen5.npz")
        )
        tcn_pt = cfg.workspace_root / "models" / "checkpoints" / "causal_fall_tcn_gen3.pt"
        if tcn_npz.exists():
            self.tcn = OnlineCausalTCNPredictor(tcn_npz, max_cached_tracks=max_cached_tracks)  # type: Optional[OnlineCausalTCNPredictor]
        elif tcn_pt.exists():
            self.tcn = OnlineCausalTCNPredictor(tcn_pt, max_cached_tracks=max_cached_tracks)
        else:
            self.tcn = None

    def reset(self) -> None:
        self.fsm.reset()
        self._tcn_still_accum.clear()
        self._tcn_prev_ts.clear()
        if self.tcn is not None:
            self.tcn.reset()

    def step_frame(
        self,
        tracked_people: Sequence[TrackedPerson],
        now_sec: float,
        frame_size: Tuple[int, int] = (640, 360),
        cam_shift_xy: Tuple[float, float] = (0.0, 0.0),
        is_camera_panning: bool = False,
    ) -> Tuple[FrameAIDecision, Dict[int, float]]:
        """
        Thực thi 1 bước thời gian nhân quả duy nhất tại t = now_sec:
        Trả về (FrameAIDecision, từ điển xác suất ngã p_tcn[track_id]).
        """
        track_probs = {}  # type: Dict[int, float]
        recent_probs = {}  # type: Dict[int, float]
        dx_bg, dy_bg = cam_shift_xy
        newly_promoted = False
        req_t_lie = float(self.cfg.kinematics.t_lie_sec)

        # Bước 1: Cập nhật xác suất nhân quả 1D-TCN trước để truyền vào bộ lọc đồng thuận nhánh trượt chậm (Soft-Slump Veto)
        for p in tracked_people:
            if self.tcn is not None:
                self.tcn.step_person_o1(
                    p.track_id,
                    now_sec,
                    p.bbox_xyxy,
                    p.keypoints_xyc,
                    p.det_conf,
                    dx_bg=dx_bg,
                    dy_bg=dy_bg,
                    is_pan=is_camera_panning,
                )
                track_probs[p.track_id] = self.tcn.get_display_prob(p.track_id)
                recent_probs[p.track_id] = self.tcn.get_recent_max_prob(p.track_id)
            else:
                track_probs[p.track_id] = 0.0

        # Bước 2: Chạy Máy trạng thái vật lý chính SpatiotemporalFallFSM
        decision = self.fsm.step(
            tracked_people,
            now_sec,
            frame_size=frame_size,
            cam_shift_xy=cam_shift_xy,
            is_camera_panning=is_camera_panning,
            tcn_soft_veto_probs=recent_probs if self.tcn is not None else None,
        )
        if self.tcn is not None and self.fsm.last_handovers:
            by_tid = {int(p.track_id): p for p in tracked_people}
            for old_tid, new_tid in self.fsm.last_handovers:
                self.tcn.handover_track(old_tid, new_tid)
                if new_tid in by_tid:
                    pn = by_tid[new_tid]
                    self.tcn.step_person_o1(
                        pn.track_id, now_sec, pn.bbox_xyxy, pn.keypoints_xyc, pn.det_conf,
                        dx_bg=dx_bg, dy_bg=dy_bg, is_pan=is_camera_panning,
                    )
                    track_probs[new_tid] = self.tcn.get_display_prob(new_tid)
                    recent_probs[new_tid] = self.tcn.get_recent_max_prob(new_tid)

        # Bước 3: Tầng đồng xác nhận 1D-TCN khi nạn nhân đã nằm sàn ĐỦ 100% thời gian đồng hồ thực T_LIE
        # (vừa cứu các ca cựa nhẹ trong LYING_VERIFY, vừa cứu ca ngã lao dọc trục camera mà luật hình học 2D bị phối cảnh che lấp!)
        base_th = self.tcn.threshold if self.tcn is not None else 0.55
        seen_ids = set()
        for p in tracked_people:
            tid = int(p.track_id)
            seen_ids.add(tid)
            pk = decision.persons.get(tid)
            if pk is None or self.tcn is None:
                continue
            wall_lying_sec = self.fsm.get_track_wall_lying_sec(tid, now_sec)
            p_now = track_probs.get(tid, 0.0)
            p_recent = recent_probs.get(tid, 0.0)
            prev_t = self._tcn_prev_ts.get(tid, now_sec)
            dt_t = max(0.0, min(0.5, now_sec - prev_t))
            self._tcn_prev_ts[tid] = now_sec

            mem = self.fsm._tracks.get(tid)
            is_plank_or_upright_sit = False
            active_pushup = pk.vy <= -0.18
            if mem is not None:
                if (now_sec - getattr(mem, "recent_pushup_sec", -999.0)) <= 1.60:
                    active_pushup = True
                if active_pushup or mem.plank_prop_accum >= 0.85 or (mem.upright_samples == 0 and len(mem.upright_time_hist) == 0):
                    is_plank_or_upright_sit = True
                if mem.sitting_pause_accum >= 0.80 and pk.aspect_ratio < 1.35:
                    is_plank_or_upright_sit = True

            # Trạng thái sập/nằm bất động theo 1D-TCN (ngoài Bed ROI, không chống tay plank, thân trên đã hạ sâu)
            tcn_collapsed_still = (
                (not pk.in_bed_roi)
                and (not is_camera_panning)
                and (not is_plank_or_upright_sit)
                and pk.state != PostureState.FALLEN_CONFIRMED
                and (pk.upper_drop_ratio >= 0.24 or (pk.height_ratio <= 0.62 and pk.torso_angle >= 60.0 and pk.aspect_ratio >= 1.26))
                and pk.motion_energy <= 0.045
                and (
                    (p_now >= max(0.62, base_th + 0.12))
                    or (p_recent >= 0.82 and p_now >= 0.38 and (pk.aspect_ratio >= 1.25 or pk.torso_angle >= 65.0 or pk.upper_drop_ratio >= 0.65))
                )
            )
            if tcn_collapsed_still:
                self._tcn_still_accum[tid] = self._tcn_still_accum.get(tid, 0.0) + dt_t
            elif pk.state == PostureState.FALLEN_CONFIRMED or (pk.aspect_ratio < 0.90 and pk.torso_angle < 35.0 and pk.upper_drop_ratio < 0.25):
                self._tcn_still_accum[tid] = 0.0
            elif active_pushup:
                self._tcn_still_accum[tid] = max(0.0, self._tcn_still_accum.get(tid, 0.0) - 2.2 * dt_t)
            else:
                self._tcn_still_accum[tid] = max(0.0, self._tcn_still_accum.get(tid, 0.0) - 0.5 * dt_t)

            verify_ok = (
                pk.state == PostureState.LYING_VERIFY
                and (not pk.bottom_clipped)
                and (not is_plank_or_upright_sit)
                and wall_lying_sec >= (req_t_lie - 1e-6)
                and pk.lying_elapsed_sec >= (0.82 * req_t_lie)
                and p_recent >= max(0.78, base_th + 0.20)
            )
            tcn_sustained_ok = self._tcn_still_accum.get(tid, 0.0) >= (req_t_lie - 1e-6)

            if (
                (not pk.in_bed_roi)
                and (not is_camera_panning)
                and (verify_ok or tcn_sustained_ok)
            ):
                if self.fsm.confirm_external_fall(tid):
                    pk.state = PostureState.FALLEN_CONFIRMED
                    self._tcn_still_accum[tid] = 0.0
                    newly_promoted = True

        # Dọn rác bộ đếm LRU
        if len(self._tcn_still_accum) > 64:
            for old_k in [k for k in list(self._tcn_still_accum.keys()) if k not in seen_ids]:
                self._tcn_still_accum.pop(old_k, None)
                self._tcn_prev_ts.pop(old_k, None)

        if newly_promoted and decision.cmd_byte != self.cfg.spi.cmd_fall_confirmed:
            active_ids = self.fsm.active_fallen_ids
            decision = FrameAIDecision(
                cmd_byte=self.cfg.spi.cmd_fall_confirmed,
                arg_byte=min(15, len(active_ids)),
                cmd_name="FALL_CONFIRMED",
                active_fallen_ids=active_ids,
                persons=decision.persons,
                timestamp_sec=now_sec,
            )

        return decision, track_probs
