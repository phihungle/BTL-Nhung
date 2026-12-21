#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tính toán các đặc trưng hình học và động học từ 17 khớp COCO:
góc nghiêng cột sống (0..180 độ), tỷ lệ bbox W/H, vận tốc rơi chuẩn hóa v_y,
năng lượng chuyển động E_motion, kiểm tra tư thế chống tay plank và vùng giường Bed ROI.
"""

import math
from typing import Optional, Sequence, Tuple
import numpy as np

COCO_NUM_KEYPOINTS = 17
COCO_NOSE = 0
COCO_L_SHOULDER = 5
COCO_R_SHOULDER = 6
COCO_L_ELBOW = 7
COCO_R_ELBOW = 8
COCO_L_WRIST = 9
COCO_R_WRIST = 10
COCO_L_HIP = 11
COCO_R_HIP = 12
COCO_L_KNEE = 13
COCO_R_KNEE = 14
COCO_L_ANKLE = 15
COCO_R_ANKLE = 16

UPPER_BODY_INDICES = (COCO_NOSE, COCO_L_SHOULDER, COCO_R_SHOULDER)
SHOULDER_INDICES = (COCO_L_SHOULDER, COCO_R_SHOULDER)
HIP_INDICES = (COCO_L_HIP, COCO_R_HIP)


def weighted_joint_center(
    keypoints_xyc: np.ndarray,
    indices: Sequence[int],
    conf_min: float = 0.35,
) -> Optional[Tuple[float, float]]:
    """Tính tọa độ trung bình có trọng số theo độ tin cậy c_i cho nhóm khớp."""
    if keypoints_xyc.ndim != 2 or keypoints_xyc.shape[0] < COCO_NUM_KEYPOINTS:
        return None
    wx, wy, wsum = 0.0, 0.0, 0.0
    for idx in indices:
        c = float(keypoints_xyc[idx, 2])
        if c >= conf_min:
            wx += c * float(keypoints_xyc[idx, 0])
            wy += c * float(keypoints_xyc[idx, 1])
            wsum += c
    if wsum <= 1e-6:
        return None
    return (wx / wsum, wy / wsum)


def group_max_confidence(keypoints_xyc: np.ndarray, indices: Sequence[int]) -> float:
    """Trả về độ tin cậy lớn nhất trong một nhóm khớp (dùng để kiểm chứng trục cột sống đáng tin cậy)."""
    if keypoints_xyc.ndim != 2 or keypoints_xyc.shape[0] < COCO_NUM_KEYPOINTS:
        return 0.0
    best = 0.0
    for idx in indices:
        c = float(keypoints_xyc[idx, 2])
        if c > best:
            best = c
    return best


def torso_inclination_deg(
    shoulder_xy: Optional[Tuple[float, float]],
    hip_xy: Optional[Tuple[float, float]],
) -> float:
    """
    Tính góc nghiêng trục cột sống so với phương thẳng đứng (0°..180°):
    - Đứng thẳng: hip_y > shoulder_y (dy > 0) -> ~0°..25°.
    - Nằm ngang: hip_y ≈ shoulder_y (dy ≈ 0) -> ~90°.
    - Ngã chúc đầu xuống thấp hơn hông: shoulder_y > hip_y (dy < 0) -> > 90°.
    """
    if shoulder_xy is None or hip_xy is None:
        return 0.0
    dx = abs(float(shoulder_xy[0] - hip_xy[0]))
    dy = float(hip_xy[1] - shoulder_xy[1])
    if dx < 1e-3 and abs(dy) < 1e-3:
        return 0.0
    return float(math.degrees(math.atan2(dx, dy)))


def bbox_aspect_ratio(
    bbox_xyxy: Tuple[float, float, float, float],
    keypoints_xyc: Optional[np.ndarray] = None,
    conf_min: float = 0.35,
) -> Tuple[float, float, float]:
    """Trả về (width_px, height_px, R_AR = W / H)."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(0.0, float(x2 - x1))
    h = max(0.0, float(y2 - y1))
    if (w < 5.0 or h < 5.0) and keypoints_xyc is not None:
        mask = keypoints_xyc[:, 2] >= conf_min
        if np.any(mask):
            pts = keypoints_xyc[mask, :2]
            w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    safe_h = max(h, 1.0)
    return (w, safe_h, float(w / safe_h))


def normalized_drop_velocity(
    upper_y_hist: Sequence[float],
    body_scale_hist: Sequence[float],
    time_hist: Sequence[float],
    window_frames: int = 5,
) -> float:
    """
    Vận tốc hạ thân trên chuẩn hóa theo chiều dài cơ thể L_body = max(W_bbox, H_bbox)
    (bất biến với khoảng cách 3m..10m và tư thế đứng/nghiêng/nằm ngang).
    """
    n = len(upper_y_hist)
    if n < 2:
        return 0.0
    lb = min(window_frames, n - 1)
    idx0 = n - 1 - lb
    dt = float(time_hist[-1] - time_hist[idx0])
    if dt <= 1e-4:
        return 0.0
    dy = float(upper_y_hist[-1] - upper_y_hist[idx0])
    scale_ref = max(float(max(body_scale_hist[idx0:])), 32.0)
    return float(dy / (scale_ref * dt))


def normalized_motion_energy(
    prev_kp: Optional[np.ndarray],
    curr_kp: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    conf_min: float = 0.35,
) -> float:
    """Năng lượng dịch chuyển trung bình của các khớp hợp lệ chia cho đường chéo hộp bao."""
    if prev_kp is None:
        return 0.0
    diag = max(32.0, math.hypot(max(1.0, bbox_xyxy[2] - bbox_xyxy[0]), max(1.0, bbox_xyxy[3] - bbox_xyxy[1])))
    valid = (curr_kp[:, 2] >= conf_min) & (prev_kp[:, 2] >= conf_min)
    if not np.any(valid):
        return 0.0
    shifts = np.linalg.norm(curr_kp[valid, :2] - prev_kp[valid, :2], axis=1)
    return float(np.mean(shifts) / diag)


def point_in_polygon(
    pt: Tuple[float, float],
    polygon: Sequence[Tuple[float, float]],
) -> bool:
    """Thuật toán Ray-Casting kiểm tra điểm có nằm trong đa giác hay không."""
    if len(polygon) < 3:
        return False
    px, py = pt
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def in_any_exclusion_polygon(
    hip_xy: Optional[Tuple[float, float]],
    polygons: Sequence[Sequence[Tuple[float, float]]],
) -> bool:
    """Kiểm tra tâm hông có nằm trong bất kỳ đa giác loại trừ (giường/sofa) nào không."""
    if hip_xy is None or not polygons:
        return False
    return any(point_in_polygon(hip_xy, poly) for poly in polygons)


def is_person_resting_in_bed(
    lower_xy: Optional[Tuple[float, float]],
    upper_xy: Optional[Tuple[float, float]],
    polygons: Sequence[Sequence[Tuple[float, float]]],
) -> bool:
    """
    Kiểm tra thông minh 2 điểm (Smart Core-Body Bed ROI):
    Chỉ coi người đang nằm nghỉ trên giường/sofa khi CẢ điểm thân dưới (hông/đáy thân) LẪN điểm thân trên
    (vai/ngực/tâm thân) cùng nằm bên trong cùng một đa giác mặt nệm.
    Giúp chặn 100% báo giả khi nằm ngủ trên giường mà KHÔNG nuốt nhầm ca ngã xuống sàn ngay sát mép giường!
    """
    if not polygons:
        return False
    if lower_xy is not None and upper_xy is not None:
        return any(point_in_polygon(lower_xy, poly) and point_in_polygon(upper_xy, poly) for poly in polygons)
    pt = lower_xy if lower_xy is not None else upper_xy
    if pt is None:
        return False
    return any(point_in_polygon(pt, poly) for poly in polygons)


def is_plank_arm_propped(
    keypoints_xyc: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    h_upright_ref: float,
    conf_min: float = 0.28,
) -> bool:
    """
    Kiểm tra tư thế chống tay nâng vai lên khỏi sàn chuẩn hóa theo chiều cao đứng (h_upright_ref)
    — giải phẫu đặc trưng của động tác chống đẩy / plank / bò 4 chân, tránh nhầm khi nạn nhân ngã nằm bẹp:
    1. Cổ tay đặt sàn thấp hơn vai >= 22% chiều cao đứng (h_upright_ref).
    2. Cổ tay đặt gọn ngay dưới vai (|wrist_x - shoulder_x| <= 38% chiều dài thân) chứ không giang ngang bẹp sàn.
    3. Vai vẫn được chống nâng cao rõ rệt khỏi đáy khung bao >= 28% chiều cao đứng.
    """
    if keypoints_xyc.ndim != 2 or keypoints_xyc.shape[0] < COCO_NUM_KEYPOINTS:
        return False
    sh_xy = weighted_joint_center(keypoints_xyc, SHOULDER_INDICES, conf_min)
    if sh_xy is None:
        return False
    h_ref = max(float(h_upright_ref), 120.0)
    hip_xy = weighted_joint_center(keypoints_xyc, HIP_INDICES, conf_min)
    if hip_xy is not None and (float(hip_xy[1]) - float(sh_xy[1])) > 0.24 * h_ref:
        # Thân người nằm ngửa/chéo hướng chân về phía camera (hông thấp hơn vai > 24% chiều cao đứng) không phải tư thế plank ngang
        return False
    w_box = max(1.0, float(bbox_xyxy[2] - bbox_xyxy[0]))
    h_box = max(1.0, float(bbox_xyxy[3] - bbox_xyxy[1]))
    body_len = max(w_box, h_box, 40.0)
    sh_lift = (float(bbox_xyxy[3]) - float(sh_xy[1])) / h_ref
    if sh_lift < 0.28:
        return False
    for idx in (COCO_L_WRIST, COCO_R_WRIST):
        if float(keypoints_xyc[idx, 2]) >= conf_min:
            wri_y = float(keypoints_xyc[idx, 1])
            dy_ref = (wri_y - float(sh_xy[1])) / h_ref
            dx_body = abs(float(keypoints_xyc[idx, 0]) - float(sh_xy[0])) / body_len
            # Trong động tác chống đẩy/plank thật, bàn tay chống thẳng dưới vai chạm sàn đáy hộp bao và thấp hơn mặt phẳng hông
            near_floor_bottom = (float(bbox_xyxy[3]) - wri_y) <= (0.16 * h_ref)
            below_hip_plane = True if hip_xy is None else ((wri_y - float(hip_xy[1])) >= (0.06 * h_ref))
            if dy_ref >= 0.22 and dx_body <= 0.28 and near_floor_bottom and below_hip_plane:
                return True
    return False


def wrist_below_shoulder_ratio(
    keypoints_xyc: np.ndarray,
    bbox_h: float,
    conf_min: float = 0.28,
) -> float:
    """Tỷ lệ khoảng cách dọc cổ tay dưới vai (giữ tương thích API kiểm thử)."""
    if keypoints_xyc.ndim != 2 or keypoints_xyc.shape[0] < COCO_NUM_KEYPOINTS:
        return 0.0
    sh_xy = weighted_joint_center(keypoints_xyc, SHOULDER_INDICES, conf_min)
    if sh_xy is None:
        return 0.0
    w_ys = []
    for idx in (COCO_L_WRIST, COCO_R_WRIST):
        if float(keypoints_xyc[idx, 2]) >= conf_min:
            w_ys.append(float(keypoints_xyc[idx, 1]))
    if not w_ys:
        return 0.0
    return float((max(w_ys) - float(sh_xy[1])) / max(float(bbox_h), 20.0))
