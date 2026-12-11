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

        # Bước 3: Tầng đồng xác nhận 1D-TCN khi nạn nhân đã nằm sàn ĐỦ 100% thời gian đồng hồ thực T_LIE
        # (giúp cứu các ca nạn nhân rên đau cựa nhẹ làm lying_accum_sec hơi thấp hơn mốc đồng hồ thực 1 chút!)
        base_th = self.tcn.threshold if self.tcn is not None else 0.55
        for p in tracked_people:
            pk = decision.persons.get(p.track_id)
            if pk is None or self.tcn is None:
                continue
            wall_lying_sec = self.fsm.get_track_wall_lying_sec(p.track_id, now_sec)
            p_recent = recent_probs.get(p.track_id, 0.0)
            verify_ok = (
                pk.state == PostureState.LYING_VERIFY
                and wall_lying_sec >= (req_t_lie - 1e-6)
                and pk.lying_elapsed_sec >= (0.82 * req_t_lie)
                and p_recent >= max(0.78, base_th + 0.20)
            )
            if (
                (not pk.in_bed_roi)
                and (not pk.bottom_clipped)
                and (not is_camera_panning)
                and verify_ok
            ):
                if self.fsm.confirm_external_fall(p.track_id):
                    pk.state = PostureState.FALLEN_CONFIRMED
                    newly_promoted = True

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
