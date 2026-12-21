#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mạng tích chập chuỗi thời gian nhân quả 1D-TCN (CausalFallTCN) và bộ suy luận thuần NumPy (.npz)
đã gộp BatchNorm để chạy trên Jetson Nano 4GB mà không cần cài PyTorch.
"""

from collections import deque
import copy
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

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
    torso_inclination_deg,
    weighted_joint_center,
)

SEQ_WIN_FRAMES = 75  # Cửa sổ trượt nhân quả 5.0 giây @ 15 Hz
NUM_CHANNELS = 12

# Bổ sung lớp PyTorch tùy chọn (chỉ nạp khi máy có cài torch để huấn luyện trên PC, không bắt buộc trên Jetson!)
try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    _HAS_TORCH = False


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt GELU chính xác khớp chuẩn nn.GELU() của PyTorch trên thuần NumPy."""
    # erf(x / sqrt(2)) xấp xỉ Abramowitz-Stegun sai số < 1.5e-7 hoặc vector hóa tanh bậc cao
    inv_sqrt2 = 0.7071067811865475
    z = x * inv_sqrt2
    # Công thức xấp xỉ giải tích chuẩn xác cực cao của erf(z) (sai số tuyệt đối < 1.2e-7 trên mọi R)
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_val = sign * (1.0 - poly * np.exp(-az * az))
    return (0.5 * x * (1.0 + erf_val)).astype(np.float32)


def _causal_conv1d_k3_np(x_bct: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    """
    Tích chập nhân quả 1D kernel_size=3 (chỉ đệm trái 2*dilation bước, KHÔNG nhìn tương lai!)
    bằng 3 phép nhân ma trận BLAS siêu tốc trên mọi phiên bản NumPy (Python 3.6+).
    x_bct: (B, C_in, T), weight: (C_out, C_in, 3), bias: (C_out,)
    """
    bsz, c_in, t_len = x_bct.shape
    pad = 2 * int(dilation)
    xp = np.zeros((bsz, c_in, t_len + pad), dtype=np.float32)
    xp[:, :, pad:] = x_bct

    s0 = xp[:, :, 0:t_len]
    s1 = xp[:, :, dilation : t_len + dilation]
    s2 = xp[:, :, 2 * dilation : t_len + 2 * dilation]

    # tensordot / matmul cho từng lát kernel k=0,1,2
    out = (
        np.einsum("oi,bit->bot", weight[:, :, 0], s0)
        + np.einsum("oi,bit->bot", weight[:, :, 1], s1)
        + np.einsum("oi,bit->bot", weight[:, :, 2], s2)
        + bias[None, :, None]
    )
    return out.astype(np.float32)


class NumpyCausalFallTCN(object):
    """Mô hình CausalFallTCN thực thi 100% bằng NumPy (đã gộp BatchNorm1d vào Conv1d, 0 MB PyTorch)."""

    def __init__(self, params: Dict[str, np.ndarray]) -> None:
        self.p = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}

    def forward_logits(self, x_bct: np.ndarray) -> np.ndarray:
        # Block 1 (dilation=1 + 1x1 residual)
        h1 = _gelu_exact_np(_causal_conv1d_k3_np(x_bct, self.p["b1_w"], self.p["b1_b"], dilation=1))
        r1 = np.einsum("oi,bit->bot", self.p["b1_res_w"][:, :, 0], x_bct) + self.p["b1_res_b"][None, :, None]
        x1 = h1 + r1

        # Block 2 (dilation=2 + identity residual)
        h2 = _gelu_exact_np(_causal_conv1d_k3_np(x1, self.p["b2_w"], self.p["b2_b"], dilation=2))
        x2 = h2 + x1

        # Block 3 (dilation=4 + identity residual)
        h3 = _gelu_exact_np(_causal_conv1d_k3_np(x2, self.p["b3_w"], self.p["b3_b"], dilation=4))
        h = h3 + x2

        # Temporal Softmax Attention + Last Step Concat
        att_logits = np.einsum("oi,bit->bot", self.p["attn_w"][:, :, 0], h) + self.p["attn_b"][None, :, None]
        att_shift = att_logits - np.max(att_logits, axis=-1, keepdims=True)
        att_w = np.exp(att_shift)
        att_w = att_w / np.maximum(np.sum(att_w, axis=-1, keepdims=True), 1e-9)

        pooled = np.sum(h * att_w, axis=-1)
        last_step = h[:, :, -1]
        feat = np.concatenate([pooled, last_step], axis=-1)

        # 2-Layer MLP Head
        hid = _gelu_exact_np(feat @ self.p["head0_w"].T + self.p["head0_b"][None, :])
        logits = (hid @ self.p["head3_w"].T + self.p["head3_b"][None, :]).squeeze(-1)
        return logits.astype(np.float32)


if _HAS_TORCH:
    class CausalConv1dBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15) -> None:
            super().__init__()
            self._pad = (kernel_size - 1) * dilation
            self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
            self.bn = nn.BatchNorm1d(out_ch)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x):
            xp = nn.functional.pad(x, (self._pad, 0))
            h = self.drop(self.act(self.bn(self.conv(xp))))
            return h + self.res(x)

    class CausalFallTCN(nn.Module):
        """Mạng TCN nhân quả siêu nhẹ (~14K tham số) dùng khi huấn luyện PyTorch trên PC."""

        def __init__(self, in_ch: int = NUM_CHANNELS, hidden: int = 32) -> None:
            super().__init__()
            self.b1 = CausalConv1dBlock(in_ch, hidden, kernel_size=3, dilation=1, dropout=0.15)
            self.b2 = CausalConv1dBlock(hidden, hidden, kernel_size=3, dilation=2, dropout=0.15)
            self.b3 = CausalConv1dBlock(hidden, hidden, kernel_size=3, dilation=4, dropout=0.20)
            self.attn = nn.Conv1d(hidden, 1, kernel_size=1)
            self.head = nn.Sequential(
                nn.Linear(hidden * 2, 24),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(24, 1),
            )

        def forward(self, x):
            h = self.b3(self.b2(self.b1(x)))
            w = torch.softmax(self.attn(h), dim=-1)
            pooled_attn = torch.sum(h * w, dim=-1)
            last_step = h[:, :, -1]
            feat = torch.cat([pooled_attn, last_step], dim=-1)
            return self.head(feat).squeeze(-1)


def fuse_pytorch_tcn_state_dict_to_numpy(
    state_dict: Dict[str, Any],
    mean_arr: np.ndarray,
    std_arr: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, np.ndarray]:
    """Gộp chính xác từng cặp Conv1d + BatchNorm1d từ state_dict PyTorch sang từ điển trọng số thuần NumPy."""

    def _to_np(t: Any) -> np.ndarray:
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().astype(np.float32)
        return np.asarray(t, dtype=np.float32)

    def _fuse_block(prefix: str) -> Tuple[np.ndarray, np.ndarray]:
        w = _to_np(state_dict["{}.conv.weight".format(prefix)])
        b = _to_np(state_dict["{}.conv.bias".format(prefix)])
        gamma = _to_np(state_dict["{}.bn.weight".format(prefix)])
        beta = _to_np(state_dict["{}.bn.bias".format(prefix)])
        rmean = _to_np(state_dict["{}.bn.running_mean".format(prefix)])
        rvar = _to_np(state_dict["{}.bn.running_var".format(prefix)])
        scale = gamma / np.sqrt(rvar + 1e-5)
        w_fused = w * scale[:, None, None]
        b_fused = (b - rmean) * scale + beta
        return w_fused.astype(np.float32), b_fused.astype(np.float32)

    b1_w, b1_b = _fuse_block("b1")
    b2_w, b2_b = _fuse_block("b2")
    b3_w, b3_b = _fuse_block("b3")

    return {
        "mean": _to_np(mean_arr),
        "std": _to_np(std_arr),
        "threshold": np.array([float(threshold)], dtype=np.float32),
        "b1_w": b1_w,
        "b1_b": b1_b,
        "b1_res_w": _to_np(state_dict["b1.res.weight"]),
        "b1_res_b": _to_np(state_dict["b1.res.bias"]),
        "b2_w": b2_w,
        "b2_b": b2_b,
        "b3_w": b3_w,
        "b3_b": b3_b,
        "attn_w": _to_np(state_dict["attn.weight"]),
        "attn_b": _to_np(state_dict["attn.bias"]),
        "head0_w": _to_np(state_dict["head.0.weight"]),
        "head0_b": _to_np(state_dict["head.0.bias"]),
        "head3_w": _to_np(state_dict["head.3.weight"]),
        "head3_b": _to_np(state_dict["head.3.bias"]),
    }


def export_tcn_pt_to_npz(pt_path: Union[str, Path], npz_out_path: Optional[Union[str, Path]] = None) -> Path:
    """Chuyển đổi checkpoint .pt của CausalFallTCN sang gói .npz thuần NumPy cho Jetson Nano."""
    if not _HAS_TORCH:
        raise RuntimeError("Cần PyTorch trên PC để chuyển đổi file .pt sang .npz lần đầu.")
    pt_p = Path(pt_path)
    out_p = Path(npz_out_path) if npz_out_path is not None else pt_p.with_suffix(".npz")
    ckpt = torch.load(str(pt_p), map_location="cpu", weights_only=True)
    fused = fuse_pytorch_tcn_state_dict_to_numpy(
        ckpt["state_dict"], ckpt["mean"], ckpt["std"], float(ckpt.get("threshold", 0.50))
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_p), **fused)
    return out_p


def sequence_to_causal_channels(
    ts: np.ndarray,
    bbs: np.ndarray,
    kps: np.ndarray,
    confs: np.ndarray,
    cam_shifts: Optional[np.ndarray] = None,
    cam_panning: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Chuyển chuỗi sang ma trận đặc trưng nhân quả (N, 12) đồng nhất hoàn toàn với bộ trích xuất trực tuyến O(1)."""
    n = len(ts)
    out = np.zeros((n, NUM_CHANNELS), dtype=np.float32)
    if n == 0:
        return out

    st = _IncrementalTrackChannelState()
    for i in range(n):
        dx_bg = float(cam_shifts[i, 0]) if cam_shifts is not None else 0.0
        dy_bg = float(cam_shifts[i, 1]) if cam_shifts is not None else 0.0
        is_pan_i = bool(cam_panning[i]) if cam_panning is not None else False
        bb_tup = (float(bbs[i, 0]), float(bbs[i, 1]), float(bbs[i, 2]), float(bbs[i, 3]))
        out[i] = st.step(float(ts[i]), bb_tup, kps[i], float(confs[i]), dx_bg=dx_bg, dy_bg=dy_bg, is_pan=is_pan_i)
    return out


def make_sliding_windows(seq_ch: np.ndarray, win: int = SEQ_WIN_FRAMES) -> np.ndarray:
    """Tạo các cửa sổ nhân quả (M, C, win) cho một chuỗi."""
    n = len(seq_ch)
    if n == 0:
        return np.zeros((1, NUM_CHANNELS, win), dtype=np.float32)
    if n < win:
        pad = np.repeat(seq_ch[:1], win - n, axis=0)
        full = np.vstack([pad, seq_ch])
        return np.transpose(full[None, :, :], (0, 2, 1)).astype(np.float32)

    idxs = list(range(win, n + 1, 3))
    if idxs[-1] != n:
        idxs.append(n)
    windows = [seq_ch[end - win : end] for end in idxs]
    return np.transpose(np.stack(windows, axis=0), (0, 2, 1)).astype(np.float32)


def generate_3d_multiview_pretrain_corpus(n_samples: int = 2200, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sinh kho tiền huấn luyện vật lý 3D Pinhole tập trung sâu vào góc lắp tường/góc phòng thực tế [12°..48°]
    (loại bỏ nhiễu góc trần thẳng đứng 90° hy hữu, bổ sung ngã từ ghế & đi/ngồi sau bàn trà).
    """
    rng = np.random.default_rng(seed) if hasattr(np.random, "default_rng") else np.random.RandomState(seed)  # type: ignore
    X_list, y_list = [], []
    dt = 1.0 / 15.0
    T = SEQ_WIN_FRAMES

    def _u(lo: float, hi: float) -> float:
        return float(rng.uniform(lo, hi))

    for i in range(n_samples):
        is_fall = (i % 2 == 1)
        pitch_deg = _u(12.0, 48.0)
        azim = _u(0.0, 2.0 * math.pi)
        dist_m = _u(2.6, 7.8)
        focal = 520.0
        pitch = math.radians(pitch_deg)
        occlude_lower = bool(_u(0.0, 1.0) < 0.30)
        occ_hip_too = bool(occlude_lower and _u(0.0, 1.0) < 0.45)

        t_arr = np.arange(T, dtype=np.float32) * dt
        ts_np = t_arr.copy()
        bbs = np.zeros((T, 4), dtype=np.float32)
        kps = np.zeros((T, 17, 3), dtype=np.float32)
        confs = np.ones(T, dtype=np.float32) * 0.88

        t_start = _u(0.4, 1.4)
        mode = 0
        fall_from_chair = bool(is_fall and _u(0.0, 1.0) < 0.35)
        if is_fall:
            dur = _u(0.38, 1.25)
        else:
            mode = int(_u(0.0, 5.999))  # 0: walk, 1: bend/pickup, 2: sit-pause-recline, 3: quick standup, 4: push-up, 5: sit upright chair/floor
            dur = _u(1.8, 3.0) if mode == 2 else _u(0.45, 0.95)
            if mode == 0:
                dur = 999.0

        walk_vx = _u(-0.85, 0.85) if (mode == 0 or (is_fall and not fall_from_chair and _u(0.0, 1.0) < 0.45)) else 0.0
        walk_vy = _u(-0.85, 0.85) if (mode == 0 or (is_fall and not fall_from_chair and _u(0.0, 1.0) < 0.45)) else 0.0

        for ti, t in enumerate(t_arr):
            z_drop_extra = 0.0
            if is_fall:
                prog = float(np.clip((t - t_start) / dur, 0.0, 1.0))
                tilt = (math.pi / 2.0) * (prog ** 1.65)
                if fall_from_chair:
                    z_drop_extra = 0.46 * (1.0 - prog)
            else:
                if mode == 0:
                    tilt = 0.05 * math.sin(3.0 * float(t))
                elif mode == 1:
                    p1 = float(np.clip((t - t_start) / 0.6, 0.0, 1.0))
                    p2 = float(np.clip((t - (t_start + 1.1)) / 0.6, 0.0, 1.0))
                    tilt = 1.05 * (p1 - p2)
                elif mode == 2:
                    p_sit = float(np.clip((t - t_start) / 0.7, 0.0, 1.0))
                    p_lie = float(np.clip((t - (t_start + 1.5)) / 1.4, 0.0, 1.0))
                    tilt = 0.30 * p_sit + (math.pi / 2.0 - 0.30) * (0.5 - 0.5 * math.cos(math.pi * p_lie))
                    z_drop_extra = 0.42 * p_sit
                elif mode == 3:
                    p1 = float(np.clip((t - t_start) / 0.45, 0.0, 1.0))
                    p2 = float(np.clip((t - (t_start + 1.15)) / 0.55, 0.0, 1.0))
                    tilt = (math.pi / 2.0) * float(np.clip(p1 - p2, 0.0, 1.0))
                elif mode == 4:
                    p_down = float(np.clip((t - t_start) / 0.8, 0.0, 1.0))
                    osc = 0.20 * math.sin(5.8 * float(t)) if t > (t_start + 0.8) else 0.0
                    tilt = (math.pi / 2.0 - 0.22) * p_down + osc
                else:
                    p_sit_fl = float(np.clip((t - t_start) / 0.75, 0.0, 1.0))
                    tilt = 0.14 * p_sit_fl
                    z_drop_extra = 0.55 * p_sit_fl

            t_walk = min(float(t), float(t_start)) if is_fall else float(t)
            cx_3d = walk_vx * (t_walk - 1.0)
            cy_3d = walk_vy * (t_walk - 1.0)
            dx_dir, dy_dir = math.cos(azim), math.sin(azim)

            def _pt3d(h_local: float, lat: float = 0.0) -> Tuple[float, float, float]:
                r_horiz = h_local * math.sin(tilt)
                z_val = max(0.06, h_local * math.cos(tilt) - z_drop_extra)
                x_val = cx_3d + r_horiz * dx_dir - lat * dy_dir
                y_val = cy_3d + r_horiz * dy_dir + lat * dx_dir
                return x_val, y_val, z_val

            pts_world = {
                0: _pt3d(1.68, 0.0),
                5: _pt3d(1.42, -0.18),
                6: _pt3d(1.42, 0.18),
                11: _pt3d(0.90, -0.14),
                12: _pt3d(0.90, 0.14),
                13: _pt3d(0.48, -0.14),
                14: _pt3d(0.48, 0.14),
                15: _pt3d(0.08, -0.12),
                16: _pt3d(0.08, 0.12),
            }

            proj_xy = []
            min_occ_idx = 11 if occ_hip_too else 13
            for k_idx, (wx, wy, wz) in pts_world.items():
                ry = wy
                rz = wz - 0.85
                cam_z = max(1.2, dist_m + ry * math.cos(pitch) - rz * math.sin(pitch))
                cam_x = wx
                cam_y = -ry * math.sin(pitch) - rz * math.cos(pitch)
                px = 320.0 + focal * (cam_x / cam_z) + float(rng.normal(0.0, 2.2))
                py = 180.0 + focal * (cam_y / cam_z) + float(rng.normal(0.0, 2.2))
                conf_kp = 0.90
                if occlude_lower and k_idx >= min_occ_idx:
                    conf_kp = 0.05
                kps[ti, k_idx] = [px, py, conf_kp]
                if conf_kp > 0.2:
                    proj_xy.append((px, py))

            if is_fall and tilt > 1.35 and _u(0.0, 1.0) < 0.22:
                confs[ti] = 0.05
            elif occ_hip_too and is_fall and tilt > 0.95:
                confs[ti] = 0.0
                kps[ti] = 0.0
            elif proj_xy:
                xs = [p[0] for p in proj_xy]
                ys = [p[1] for p in proj_xy]
                bbs[ti] = [min(xs) - 14.0, min(ys) - 14.0, max(xs) + 14.0, max(ys) + 14.0]

        ch_seq = sequence_to_causal_channels(ts_np, bbs, kps, confs)
        X_list.append(np.transpose(ch_seq, (1, 0)))
        y_list.append(1.0 if is_fall else 0.0)

    return np.stack(X_list, axis=0).astype(np.float32), np.array(y_list, dtype=np.float32)


class _IncrementalTrackChannelState(object):
    """Bộ trích xuất 12 kênh động học nhân quả O(1) mỗi frame (đồng nhất 100% giữa Offline và Live RTSP)."""

    def __init__(self) -> None:
        self.ema_ux = None  # type: Optional[float]
        self.ema_uy = None  # type: Optional[float]
        self.ema_cx = None  # type: Optional[float]
        self.ema_cy = None  # type: Optional[float]
        self.h_ref = 180.0
        self.uy_ref = 180.0
        self.area_ref = 18000.0
        self.up_samples = 0
        self.ux_h = deque(maxlen=8)  # type: Deque[float]
        self.uy_h = deque(maxlen=8)  # type: Deque[float]
        self.sc_h = deque(maxlen=8)  # type: Deque[float]
        self.ang_h = deque(maxlen=8)  # type: Deque[float]
        self.t_h = deque(maxlen=8)  # type: Deque[float]
        self.prev_det_t = -999.0
        self.last_vec = np.zeros(NUM_CHANNELS, dtype=np.float32)

    def step(
        self,
        t: float,
        bb: Tuple[float, float, float, float],
        kps: np.ndarray,
        conf: float,
        dx_bg: float = 0.0,
        dy_bg: float = 0.0,
        is_pan: bool = False,
    ) -> np.ndarray:
        if (abs(dx_bg) > 0.1 or abs(dy_bg) > 0.1) and self.ema_ux is not None:
            self.ema_ux += dx_bg
            self.ema_uy += dy_bg
            self.ema_cx += dx_bg
            self.ema_cy += dy_bg
            self.uy_ref += dy_bg
            self.ux_h = deque([x + dx_bg for x in self.ux_h], maxlen=8)
            self.uy_h = deque([y + dy_bg for y in self.uy_h], maxlen=8)

        if conf >= 0.22 and (bb[2] - bb[0]) > 2.0:
            w, h, ar = bbox_aspect_ratio(bb, kps, 0.20)
            elong = max(w, h) / max(min(w, h), 1.0)
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            sh_true = weighted_joint_center(kps, SHOULDER_INDICES, 0.45)
            hp_true = weighted_joint_center(kps, HIP_INDICES, 0.45)
            sh = weighted_joint_center(kps, SHOULDER_INDICES, 0.20) or weighted_joint_center(kps, (COCO_NOSE,), 0.20)
            hp = weighted_joint_center(kps, HIP_INDICES, 0.20) or weighted_joint_center(
                kps, (COCO_L_KNEE, COCO_R_KNEE, COCO_L_ANKLE, COCO_R_ANKLE), 0.20
            )
            up = weighted_joint_center(kps, UPPER_BODY_INDICES, 0.20)
            ang = torso_inclination_deg(sh, hp) if (sh and hp) else (78.0 if ar >= 1.30 else 0.0)
            spine_len = math.hypot(hp_true[0] - sh_true[0], hp_true[1] - sh_true[1]) if (sh_true and hp_true) else 0.0
            est_h = max(h, 2.20 * spine_len if ang <= 36.0 else 0.0)

            rux = up[0] if up is not None else cx
            ruy = up[1] if up is not None else bb[1]
            reacquired = (self.prev_det_t > -900.0) and ((t - self.prev_det_t) > 0.16)
            self.prev_det_t = t
            if reacquired:
                self.ux_h.clear()
                self.uy_h.clear()
                self.sc_h.clear()
                self.ang_h.clear()
                self.t_h.clear()
                self.ema_ux = rux if self.ema_ux is None else (0.50 * rux + 0.50 * self.ema_ux)
                self.ema_uy = ruy if self.ema_uy is None else (0.50 * ruy + 0.50 * self.ema_uy)
                c_shift = 0.0
                self.ema_cx = cx
                self.ema_cy = cy
            else:
                alpha_u = min(0.72, max(0.36, 0.82 * conf))
                self.ema_ux = rux if self.ema_ux is None else (alpha_u * rux + (1.0 - alpha_u) * self.ema_ux)
                self.ema_uy = ruy if self.ema_uy is None else (alpha_u * ruy + (1.0 - alpha_u) * self.ema_uy)
                diag = max(36.0, math.hypot(w, h))
                c_shift = math.hypot(cx - self.ema_cx, cy - self.ema_cy) / diag if self.ema_cx is not None else 0.0
                self.ema_cx = cx if self.ema_cx is None else (0.65 * cx + 0.35 * self.ema_cx)
                self.ema_cy = cy if self.ema_cy is None else (0.65 * cy + 0.35 * self.ema_cy)

            is_up = (ang <= 35.0 and ar <= 0.85)
            cand_hr = est_h / max(self.h_ref, 50.0) if self.up_samples > 0 else 1.0
            if is_up and est_h >= 40.0 and (self.up_samples < 2 or cand_hr >= 0.85):
                if self.up_samples == 0:
                    self.h_ref, self.uy_ref, self.area_ref = max(est_h, 50.0), self.ema_uy, max(1200.0, w * est_h)
                else:
                    self.h_ref = 0.88 * self.h_ref + 0.12 * max(est_h, 50.0)
                    self.uy_ref = 0.88 * self.uy_ref + 0.12 * self.ema_uy
                    self.area_ref = 0.88 * self.area_ref + 0.12 * max(1200.0, w * est_h)
                self.up_samples += 1

            sc = max(w, h, 2.20 * spine_len, 0.80 * self.h_ref if self.up_samples > 0 else 0.0, 40.0)
            self.ux_h.append(self.ema_ux)
            self.uy_h.append(self.ema_uy)
            self.sc_h.append(sc)
            self.ang_h.append(ang)
            self.t_h.append(t)

            vy, vr, om = 0.0, 0.0, 0.0
            if len(self.t_h) >= 5:
                lb = min(5, len(self.t_h) - 1)
                dt = max(self.t_h[-1] - self.t_h[-1 - lb], 1e-3)
                sc_w = max(max(list(self.sc_h)[-1 - lb :]), 40.0)
                dx = self.ux_h[-1] - self.ux_h[-1 - lb]
                dy = self.uy_h[-1] - self.uy_h[-1 - lb]
                vy_raw = dy / (sc_w * dt)
                vr_raw = math.hypot(dx, dy) / (sc_w * dt)
                om = (self.ang_h[-1] - self.ang_h[-1 - lb]) / (100.0 * dt)
                if is_pan:
                    vy = max(0.0, vy_raw - 0.24) if vy_raw >= 0.0 else min(0.0, vy_raw + 0.24)
                    vr = max(0.0, vr_raw - 0.24)
                else:
                    vy, vr = vy_raw, vr_raw

            rad = math.radians(min(max(ang, 0.0), 180.0))
            hr = h / max(self.h_ref, 50.0)
            ar_r = (w * h) / max(self.area_ref, 1200.0)
            u_drop = (self.ema_uy - self.uy_ref) / max(self.h_ref, 60.0)
            self.last_vec = np.array(
                [
                    np.clip(vy, -3.0, 4.0),
                    np.clip(vr, 0.0, 4.5),
                    np.clip(om, -3.0, 3.0),
                    math.sin(rad),
                    math.cos(rad),
                    np.clip(math.log(max(ar, 0.15)), -2.0, 2.0),
                    np.clip(hr, 0.1, 2.0),
                    np.clip(ar_r, 0.1, 3.5),
                    np.clip(elong / 2.0, 0.4, 3.0),
                    np.clip(u_drop, -1.0, 2.0),
                    np.clip(c_shift * 5.0, 0.0, 2.0),
                    1.0,
                ],
                dtype=np.float32,
            )
            return self.last_vec

        vec = self.last_vec.copy()
        vec[0], vec[1], vec[2], vec[10], vec[11] = 0.0, 0.0, 0.0, 0.0, 0.0
        self.last_vec = vec
        return vec


class OnlineCausalTCNPredictor(object):
    """
    Bộ dự đoán trực tuyến 24/7 O(1) thuần NumPy (~0.08 ms/frame, 0 MB PyTorch RAM!):
    - Đọc trực tiếp file .npz (hoặc tự động gộp từ .pt nếu truyền đường dẫn .pt trên PC).
    - Tích hợp thu hồi bộ nhớ LRU (max_cached_tracks = 64) chống rò rỉ RAM suốt nhiều năm.
    """

    def __init__(
        self,
        weights_path: Union[str, Path],
        threshold: float = 0.50,
        device: str = "cpu",
        max_cached_tracks: int = 64,
    ) -> None:
        wp = Path(weights_path)
        npz_cand = wp if wp.suffix == ".npz" else wp.with_suffix(".npz")

        if npz_cand.exists() and (wp.suffix == ".npz" or not wp.exists() or npz_cand.stat().st_mtime >= wp.stat().st_mtime):
            raw_npz = np.load(str(npz_cand))
            params = {k: raw_npz[k] for k in raw_npz.files}
        elif wp.exists() and _HAS_TORCH:
            ckpt = torch.load(str(wp), map_location="cpu", weights_only=True)
            params = fuse_pytorch_tcn_state_dict_to_numpy(
                ckpt["state_dict"], ckpt["mean"], ckpt["std"], float(ckpt.get("threshold", threshold))
            )
            np.savez_compressed(str(npz_cand), **params)
        elif npz_cand.exists():
            raw_npz = np.load(str(npz_cand))
            params = {k: raw_npz[k] for k in raw_npz.files}
        else:
            raise FileNotFoundError("Không tìm thấy trọng số TCN (.npz / .pt) tại: {}".format(wp))

        self._mean = np.asarray(params["mean"], dtype=np.float32)
        self._std = np.asarray(params["std"], dtype=np.float32)
        self.threshold = float(np.asarray(params.get("threshold", [threshold])).ravel()[0])
        self.np_model = NumpyCausalFallTCN(params)
        self._max_tracks = max_cached_tracks
        self._buffers = {}  # type: Dict[int, Deque[np.ndarray]]
        self._states = {}  # type: Dict[int, _IncrementalTrackChannelState]
        self._recent_probs = {}  # type: Dict[int, Deque[float]]
        self._ema_probs = {}  # type: Dict[int, float]
        self._last_step = {}  # type: Dict[int, int]
        self._step_clock = 0

    @property
    def cached_track_count(self) -> int:
        return len(self._buffers)

    def reset(self) -> None:
        self._buffers.clear()
        self._states.clear()
        self._recent_probs.clear()
        self._ema_probs.clear()
        self._last_step.clear()
        self._step_clock = 0

    def handover_track(self, old_tid: int, new_tid: int) -> None:
        """Kế thừa bộ đệm 75 frame và chuẩn chiều cao đứng khi ByteTrack/FSM bàn giao Track ID."""
        o_id, n_id = int(old_tid), int(new_tid)
        if o_id == n_id or o_id not in self._states:
            return
        self._states[n_id] = copy.deepcopy(self._states[o_id])
        if o_id in self._buffers:
            self._buffers[n_id] = deque(self._buffers[o_id], maxlen=SEQ_WIN_FRAMES)
        if o_id in self._recent_probs:
            self._recent_probs[n_id] = deque(self._recent_probs[o_id], maxlen=56)
        if o_id in self._ema_probs:
            self._ema_probs[n_id] = float(self._ema_probs[o_id])
        self._last_step[n_id] = self._step_clock

    def prune_stale_tracks(self, active_ids: Sequence[int] = ()) -> None:
        keep = set(int(x) for x in active_ids)
        if len(self._buffers) <= self._max_tracks:
            return
        for tid, _ in sorted(self._last_step.items(), key=lambda kv: kv[1]):
            if len(self._buffers) <= self._max_tracks:
                break
            if tid not in keep:
                self._buffers.pop(tid, None)
                self._states.pop(tid, None)
                self._recent_probs.pop(tid, None)
                self._ema_probs.pop(tid, None)
                self._last_step.pop(tid, None)

    def _infer_probs_np(self, wins_bct: np.ndarray) -> np.ndarray:
        xn = (wins_bct - self._mean) / np.maximum(self._std, 1e-6)
        logits = np.clip(self.np_model.forward_logits(xn), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def predict_sequence_max_prob(self, seq_ch: np.ndarray) -> float:
        wins = make_sliding_windows(seq_ch, SEQ_WIN_FRAMES)
        probs = self._infer_probs_np(wins)
        if len(seq_ch) >= 4:
            tail = seq_ch[-4:]
            recovered_tail = (
                np.mean(
                    (tail[:, 4] > 0.82)
                    & (tail[:, 5] < -0.05)
                    & (tail[:, 6] >= 0.72)
                    & (tail[:, 9] <= 0.25)
                    & (tail[:, 11] > 0.5)
                )
                >= 0.5
            )
            if recovered_tail:
                return float(probs[-1])
        return float(np.max(probs))

    def step_track_prob(self, track_id: int, ch_vec_12: np.ndarray) -> float:
        self._step_clock += 1
        self._last_step[track_id] = self._step_clock
        buf = self._buffers.setdefault(track_id, deque(maxlen=SEQ_WIN_FRAMES))
        buf.append(ch_vec_12.astype(np.float32))
        if len(self._buffers) > self._max_tracks:
            self.prune_stale_tracks([track_id])
        arr = np.stack(list(buf), axis=0)
        if len(arr) < SEQ_WIN_FRAMES:
            pad = np.repeat(arr[:1], SEQ_WIN_FRAMES - len(arr), axis=0)
            arr = np.vstack([pad, arr])
        xt = np.transpose(arr[None, :, :], (0, 2, 1)).astype(np.float32)
        p_inst = float(self._infer_probs_np(xt)[0])

        p_hist = self._recent_probs.setdefault(track_id, deque(maxlen=56))
        prev_ema = self._ema_probs.get(track_id, p_inst)
        # Nếu đối tượng đang đứng/ngồi thẳng lưng rõ rệt (cos(ang)>0.80 & log(ar)<0.05), giảm nhanh EMA & xóa đỉnh cũ!
        is_upright_torso = (
            ch_vec_12[11] > 0.5
            and ch_vec_12[4] > 0.80
            and ch_vec_12[5] < 0.05
        )
        if is_upright_torso:
            p_hist.clear()
            p_ema = 0.25 * p_inst + 0.35 * prev_ema
        elif p_inst >= prev_ema:
            p_ema = 0.60 * p_inst + 0.40 * prev_ema
        else:
            p_ema = 0.30 * p_inst + 0.70 * prev_ema
        self._ema_probs[track_id] = float(np.clip(p_ema, 0.0, 1.0))
        p_hist.append(max(p_inst, self._ema_probs[track_id]))
        return p_inst

    def get_display_prob(self, track_id: int) -> float:
        return float(self._ema_probs.get(track_id, 0.0))

    def get_recent_max_prob(self, track_id: int) -> float:
        p_hist = self._recent_probs.get(track_id)
        return float(max(p_hist)) if p_hist else 0.0

    def step_person_o1(
        self,
        track_id: int,
        t_sec: float,
        bbox_xyxy: Tuple[float, float, float, float],
        keypoints_xyc: np.ndarray,
        det_conf: float,
        dx_bg: float = 0.0,
        dy_bg: float = 0.0,
        is_pan: bool = False,
    ) -> float:
        st = self._states.setdefault(track_id, _IncrementalTrackChannelState())
        ch_vec = st.step(t_sec, bbox_xyxy, keypoints_xyc, det_conf, dx_bg=dx_bg, dy_bg=dy_bg, is_pan=is_pan)
        return self.step_track_prob(track_id, ch_vec)
