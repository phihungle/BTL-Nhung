#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suy luận 17 khớp xương COCO (hỗ trợ TensorRT FP16 qua ctypes libcudart, ONNX Opset-12, Ultralytics)
và theo dõi đa người bằng ByteTrack 2 tầng (thuần NumPy, chạy được trên Python 3.6.9 Jetson Nano).
"""

import ctypes
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .features_17kp import COCO_NUM_KEYPOINTS


class TrackedPerson(object):
    def __init__(
        self,
        track_id: int,
        bbox_xyxy: Tuple[float, float, float, float],
        keypoints_xyc: np.ndarray,
        det_conf: float,
        timestamp_sec: float,
    ) -> None:
        self.track_id = int(track_id)
        self.bbox_xyxy = bbox_xyxy
        self.keypoints_xyc = keypoints_xyc
        self.det_conf = float(det_conf)
        self.timestamp_sec = float(timestamp_sec)


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    inter_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return float(inter / ua) if ua > 1e-6 else 0.0


def letterbox_pose_image(
    img_bgr: np.ndarray,
    net_w: int = 640,
    net_h: int = 384,
) -> Tuple[np.ndarray, float, int, int]:
    """
    Chuẩn hóa ảnh đầu vào sang kích thước mạng [net_h=384, net_w=640] giữ nguyên tỷ lệ (không méo khớp):
    Với ảnh 16:9 640×360 -> scale = 1.0, pad_left = 0, pad_top = 12 (viền xám 114 trên & dưới 12 px).
    Trả về (padded_bgr, scale, pad_left, pad_top).
    """
    src_h, src_w = img_bgr.shape[:2]
    scale = min(float(net_w) / max(src_w, 1), float(net_h) / max(src_h, 1))
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    resized = img_bgr if (new_w == src_w and new_h == src_h) else cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = net_w - new_w
    dh = net_h - new_h
    pad_left = dw // 2
    pad_right = dw - pad_left
    pad_top = dh // 2
    pad_bottom = dh - pad_top
    if dw > 0 or dh > 0:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
    else:
        padded = resized
    return padded, scale, pad_left, pad_top


def decode_yolov8_pose_tensor(
    raw_output: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    scale: float,
    pad_left: int,
    pad_top: int,
    orig_w: int,
    orig_h: int,
    max_det: int = 20,
) -> List[Tuple[Tuple[float, float, float, float], np.ndarray, float]]:
    """
    Giải mã đầu ra chuẩn của YOLOv8n-pose [1, 56, 5040] (hoặc [56, N]) sang danh sách
    (bbox_xyxy, keypoints_17x3, det_conf) trên tọa độ khung hình gốc (orig_w × orig_h).
    """
    pred = raw_output[0] if raw_output.ndim == 3 else raw_output
    if pred.shape[0] == 56 and pred.shape[1] != 56:
        pred = pred.T  # (N, 56)

    scores = pred[:, 4]
    mask = scores >= conf_thresh
    if not np.any(mask):
        return []

    cand = pred[mask]
    cand_scores = scores[mask]

    cx = cand[:, 0]
    cy = cand[:, 1]
    bw = cand[:, 2]
    bh = cand[:, 3]
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh

    # Vectorized Greedy NMS theo điểm tin cậy giảm dần
    order = np.argsort(-cand_scores)
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []  # type: List[int]
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        order = rest[iou <= iou_thresh]

    inv_scale = 1.0 / max(scale, 1e-6)
    out = []  # type: List[Tuple[Tuple[float, float, float, float], np.ndarray, float]]
    for idx in keep:
        bx1 = float(np.clip((x1[idx] - pad_left) * inv_scale, 0.0, orig_w))
        by1 = float(np.clip((y1[idx] - pad_top) * inv_scale, 0.0, orig_h))
        bx2 = float(np.clip((x2[idx] - pad_left) * inv_scale, 0.0, orig_w))
        by2 = float(np.clip((y2[idx] - pad_top) * inv_scale, 0.0, orig_h))
        if (bx2 - bx1) < 4.0 or (by2 - by1) < 4.0:
            continue

        kp_raw = cand[idx, 5:56].reshape((COCO_NUM_KEYPOINTS, 3)).astype(np.float32)
        kp_out = np.zeros((COCO_NUM_KEYPOINTS, 3), dtype=np.float32)
        kp_out[:, 0] = np.clip((kp_raw[:, 0] - pad_left) * inv_scale, 0.0, orig_w)
        kp_out[:, 1] = np.clip((kp_raw[:, 1] - pad_top) * inv_scale, 0.0, orig_h)
        kp_out[:, 2] = np.clip(kp_raw[:, 2], 0.0, 1.0)
        out.append(((bx1, by1, bx2, by2), kp_out, float(cand_scores[idx])))
    return out


class _KalmanTrackState(object):
    """Trạng thái lọc α-β hộp bao cho ByteTrack hai tầng (dự báo vị trí mượt khi bị che khuất / nhòe)."""

    def __init__(self, track_id: int, bbox: Tuple[float, float, float, float], ts: float) -> None:
        self.track_id = track_id
        self.cx = 0.5 * (bbox[0] + bbox[2])
        self.cy = 0.5 * (bbox[1] + bbox[3])
        self.w = max(4.0, bbox[2] - bbox[0])
        self.h = max(4.0, bbox[3] - bbox[1])
        self.vx = 0.0
        self.vy = 0.0
        self.last_ts = ts
        self.hits = 1

    def predict_box(self, ts: float) -> Tuple[float, float, float, float]:
        dt = max(0.0, min(0.5, ts - self.last_ts))
        px = self.cx + self.vx * dt
        py = self.cy + self.vy * dt
        return (px - 0.5 * self.w, py - 0.5 * self.h, px + 0.5 * self.w, py + 0.5 * self.h)

    def update(self, bbox: Tuple[float, float, float, float], ts: float) -> None:
        dt = max(1e-3, min(0.5, ts - self.last_ts))
        ncx = 0.5 * (bbox[0] + bbox[2])
        ncy = 0.5 * (bbox[1] + bbox[3])
        nw = max(4.0, bbox[2] - bbox[0])
        nh = max(4.0, bbox[3] - bbox[1])
        inst_vx = (ncx - self.cx) / dt
        inst_vy = (ncy - self.cy) / dt
        self.vx = 0.65 * self.vx + 0.35 * np.clip(inst_vx, -900.0, 900.0)
        self.vy = 0.65 * self.vy + 0.35 * np.clip(inst_vy, -900.0, 900.0)
        self.cx = ncx
        self.cy = ncy
        self.w = 0.25 * self.w + 0.75 * nw
        self.h = 0.25 * self.h + 0.75 * nh
        self.last_ts = ts
        self.hits += 1


class IoUTrackerFallback(object):
    """
    ByteTrack Hai Tầng nhẹ thuần NumPy (Two-Stage High/Low Confidence Association - Zhang et al., ECCV 2022):
    - Tầng 1: Ghép các hộp bao điểm cao (conf >= high_thresh) với quỹ đạo dự báo Kalman.
    - Tầng 2: Ghép các hộp bao điểm thấp (low_thresh <= conf < high_thresh, xuất hiện khi người ngã nhòe hoặc
      khuất nửa người sau bàn trà / đêm IR) với các Track đang hoạt động chưa khớp ở Tầng 1!
    - Tự động thu hồi bộ nhớ (max_tracks=64) đảm bảo chạy 24/7 trên Jetson Nano 4GB.
    """

    def __init__(
        self,
        iou_thresh: float = 0.25,
        max_lost_sec: float = 2.0,
        low_conf_floor: float = 0.14,
        max_tracks: int = 64,
    ) -> None:
        self._iou_thresh = iou_thresh
        self._max_lost_sec = max_lost_sec
        self._low_floor = low_conf_floor
        self._max_tracks = max_tracks
        self._next_id = 1
        self._tracks = {}  # type: Dict[int, _KalmanTrackState]

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _greedy_associate(
        self,
        cand_dets: Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, float]],
        avail_tids: List[int],
        pred_boxes: Dict[int, Tuple[float, float, float, float]],
        min_iou: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not cand_dets or not avail_tids:
            return [], list(range(len(cand_dets))), list(avail_tids)

        pairs = []  # type: List[Tuple[float, int, int]]
        for d_idx, (bbox, _, _) in enumerate(cand_dets):
            for tid in avail_tids:
                sc = box_iou(bbox, pred_boxes[tid])
                if sc >= min_iou:
                    pairs.append((sc, d_idx, tid))
        pairs.sort(key=lambda x: -x[0])

        matched_d = set()
        matched_t = set()
        matches = []  # type: List[Tuple[int, int]]
        for _, d_idx, tid in pairs:
            if d_idx in matched_d or tid in matched_t:
                continue
            matched_d.add(d_idx)
            matched_t.add(tid)
            matches.append((d_idx, tid))

        unmatched_d = [i for i in range(len(cand_dets)) if i not in matched_d]
        unmatched_t = [t for t in avail_tids if t not in matched_t]
        return matches, unmatched_d, unmatched_t

    def update(
        self,
        detections: Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, float]],
        timestamp_sec: float,
        high_conf_thresh: float = 0.24,
    ) -> List[TrackedPerson]:
        for tid in [k for k, st in self._tracks.items() if (timestamp_sec - st.last_ts) > self._max_lost_sec]:
            self._tracks.pop(tid, None)

        if len(self._tracks) > self._max_tracks:
            oldest = sorted(self._tracks.items(), key=lambda kv: kv[1].last_ts)
            for tid, _ in oldest[: len(self._tracks) - self._max_tracks]:
                self._tracks.pop(tid, None)

        high_dets = [d for d in detections if d[2] >= high_conf_thresh]
        low_dets = [d for d in detections if self._low_floor <= d[2] < high_conf_thresh]

        pred_boxes = {tid: st.predict_box(timestamp_sec) for tid, st in self._tracks.items()}
        all_tids = sorted(self._tracks.keys())

        # Stage 1: High-confidence detections
        m1, un_d_high, rem_tids = self._greedy_associate(high_dets, all_tids, pred_boxes, self._iou_thresh)
        out = []  # type: List[TrackedPerson]

        for d_idx, tid in m1:
            bbox, kps, conf = high_dets[d_idx]
            self._tracks[tid].update(bbox, timestamp_sec)
            out.append(TrackedPerson(tid, bbox, kps, conf, timestamp_sec))

        # Stage 2: Low-confidence detections rescue active tracks (ByteTrack core insight!)
        m2, _, rem_tids2 = self._greedy_associate(low_dets, rem_tids, pred_boxes, max(0.22, self._iou_thresh))
        for d_idx, tid in m2:
            bbox, kps, conf = low_dets[d_idx]
            self._tracks[tid].update(bbox, timestamp_sec)
            out.append(TrackedPerson(tid, bbox, kps, conf, timestamp_sec))

        # Stage 3: Liên kết chuyển pha Đứng <-> Nằm (Aspect-Flip Continuity):
        # Khi người thật đổ ngã nhanh từ khung dọc sang khung ngang (hoặc đứng bật dậy), IoU tụt xuống 0.06..0.24
        # dù tâm cơ thể vẫn ở ngay vị trí cũ; giữ nguyên Track ID giúp bảo toàn chuỗi 75 frame cho 1D-TCN & FSM.
        still_unmatched_high = []  # type: List[int]
        avail_flip_tids = [
            t for t in rem_tids2
            if (timestamp_sec - self._tracks[t].last_ts) <= 0.45 and self._tracks[t].hits >= 2
        ]
        used_flip_tids = set()
        for d_idx in un_d_high:
            bbox, kps, conf = high_dets[d_idx]
            dcx = 0.5 * (bbox[0] + bbox[2])
            dcy = 0.5 * (bbox[1] + bbox[3])
            dw = max(4.0, bbox[2] - bbox[0])
            dh = max(4.0, bbox[3] - bbox[1])
            d_ar = dw / dh
            best_tid = None
            best_dist = 1e9
            for tid in avail_flip_tids:
                if tid in used_flip_tids:
                    continue
                st_t = self._tracks[tid]
                t_ar = st_t.w / max(st_t.h, 4.0)
                c_dist = float(np.hypot(dcx - st_t.cx, dcy - st_t.cy))
                max_span = 0.68 * max(st_t.w, st_t.h, dw, dh)
                area_rat = (dw * dh) / max(16.0, st_t.w * st_t.h)
                iou_flip = box_iou(bbox, pred_boxes[tid])
                aspect_flipped = (t_ar < 0.98 and d_ar >= 1.12) or (t_ar >= 1.12 and d_ar < 0.98)
                if c_dist <= max_span and 0.28 <= area_rat <= 3.40 and (iou_flip >= 0.06 or aspect_flipped):
                    if c_dist < best_dist:
                        best_dist = c_dist
                        best_tid = tid
            if best_tid is not None:
                used_flip_tids.add(best_tid)
                self._tracks[best_tid].update(bbox, timestamp_sec)
                out.append(TrackedPerson(best_tid, bbox, kps, conf, timestamp_sec))
            else:
                still_unmatched_high.append(d_idx)

        # Spawn new tracks only from unmatched high-confidence detections
        for d_idx in still_unmatched_high:
            bbox, kps, conf = high_dets[d_idx]
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _KalmanTrackState(tid, bbox, timestamp_sec)
            out.append(TrackedPerson(tid, bbox, kps, conf, timestamp_sec))

        return out


CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2


class _CudartRuntime(object):
    """
    Wrapper CUDA Runtime siêu nhẹ dùng hoàn toàn thư viện chuẩn `ctypes` của Python 3.6+ gọi thẳng `libcudart.so`
    có sẵn trên NVIDIA JetPack 4.6.5 (KHÔNG cần biên dịch hay cài thêm `pycuda` trên Jetson Nano!).
    """

    _CANDIDATES = (
        "libcudart.so",
        "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so.10.2",
        "/usr/local/cuda-10.2/lib64/libcudart.so.10.2",
        "/usr/local/cuda/lib64/libcudart.so.10.2",
        "/usr/local/cuda/lib64/libcudart.so",
        "libcudart.so.10.2",
        "libcudart.so.11.0",
        "libcudart.so.12",
    )

    def __init__(self, lib_path: Optional[str] = None) -> None:
        lib = None
        last_err = None
        cands = (lib_path,) if lib_path else self._CANDIDATES
        for cand in cands:
            try:
                lib = ctypes.CDLL(cand)
                break
            except Exception as exc:
                last_err = exc
        if lib is None:
            raise OSError("Không nạp được libcudart.so ({})".format(last_err))
        self._lib = lib

        self._lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self._lib.cudaSetDevice.restype = ctypes.c_int

        self._lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._lib.cudaMalloc.restype = ctypes.c_int

        self._lib.cudaFree.argtypes = [ctypes.c_void_p]
        self._lib.cudaFree.restype = ctypes.c_int

        self._lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._lib.cudaMemcpyAsync.restype = ctypes.c_int

        self._lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.cudaStreamCreate.restype = ctypes.c_int

        self._lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self._lib.cudaStreamSynchronize.restype = ctypes.c_int

        self._lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self._lib.cudaStreamDestroy.restype = ctypes.c_int

        self._check(self._lib.cudaSetDevice(0), "cudaSetDevice")

    @staticmethod
    def _check(code: int, op: str) -> None:
        if int(code) != 0:
            raise RuntimeError("CUDA Runtime lỗi {} tại {}".format(code, op))

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self._lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(int(nbytes))), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self._lib.cudaFree(ptr)

    def create_stream(self) -> ctypes.c_void_p:
        st = ctypes.c_void_p()
        self._check(self._lib.cudaStreamCreate(ctypes.byref(st)), "cudaStreamCreate")
        return st

    def destroy_stream(self, st: ctypes.c_void_p) -> None:
        if st and st.value:
            self._lib.cudaStreamDestroy(st)

    def memcpy_htod_async(self, dst_dev: ctypes.c_void_p, src_host_arr: np.ndarray, stream: ctypes.c_void_p) -> None:
        self._check(
            self._lib.cudaMemcpyAsync(
                dst_dev,
                src_host_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(src_host_arr.nbytes),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def memcpy_dtoh_async(self, dst_host_arr: np.ndarray, src_dev: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._check(
            self._lib.cudaMemcpyAsync(
                dst_host_arr.ctypes.data_as(ctypes.c_void_p),
                src_dev,
                ctypes.c_size_t(dst_host_arr.nbytes),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )

    def synchronize_stream(self, stream: ctypes.c_void_p) -> None:
        self._check(self._lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


class _TensorRT8PoseBackend(object):
    """
    Backend suy luận trực tiếp TensorRT 8.x (.engine FP16) trên NVIDIA Jetson Nano (Python 3.6.9):
    Ưu tiên gọi thẳng `libcudart.so` qua `ctypes` (0 cần cài `pycuda`), dự phòng `pycuda` nếu cần.
    """

    def __init__(self, engine_path: str, net_w: int = 640, net_h: int = 384) -> None:
        import tensorrt as trt  # type: ignore

        self._net_w = net_w
        self._net_h = net_h
        self._cudart = None  # type: Optional[_CudartRuntime]
        self._pycuda = None
        self._stream = None
        self._bindings = []  # type: List[int]
        self._dev_ptrs = []  # type: List[ctypes.c_void_p]
        self._host_in = None
        self._dev_in = None
        self._host_out = None
        self._dev_out = None
        self._in_dtype = np.float32
        self._out_shape = (1, 56, 5040)

        try:
            self._cudart = _CudartRuntime()
        except Exception:
            import pycuda.autoinit  # type: ignore  # noqa: F401
            import pycuda.driver as cuda  # type: ignore

            self._pycuda = cuda

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError("Không thể giải mã TensorRT engine: {}".format(engine_path))
        self._context = self._engine.create_execution_context()

        if self._cudart is not None:
            self._stream = self._cudart.create_stream()
            for i in range(self._engine.num_bindings):
                shape = tuple(self._engine.get_binding_shape(i))
                dtype = trt.nptype(self._engine.get_binding_dtype(i))
                size = int(np.prod(shape))
                host_mem = np.ascontiguousarray(np.empty(size, dtype=dtype))
                dev_ptr = self._cudart.malloc(host_mem.nbytes)
                self._dev_ptrs.append(dev_ptr)
                self._bindings.append(int(dev_ptr.value))
                if self._engine.binding_is_input(i):
                    self._host_in = host_mem
                    self._dev_in = dev_ptr
                    self._in_dtype = dtype
                else:
                    self._host_out = host_mem
                    self._dev_out = dev_ptr
                    self._out_shape = shape
        else:
            cuda = self._pycuda
            self._stream = cuda.Stream()
            for i in range(self._engine.num_bindings):
                shape = tuple(self._engine.get_binding_shape(i))
                dtype = trt.nptype(self._engine.get_binding_dtype(i))
                size = int(np.prod(shape))
                host_mem = cuda.pagelocked_empty(size, dtype)
                dev_mem = cuda.mem_alloc(host_mem.nbytes)
                self._bindings.append(int(dev_mem))
                if self._engine.binding_is_input(i):
                    self._host_in = host_mem
                    self._dev_in = dev_mem
                    self._in_dtype = dtype
                else:
                    self._host_out = host_mem
                    self._dev_out = dev_mem
                    self._out_shape = shape

    def infer_raw(self, blob_bchw: np.ndarray) -> np.ndarray:
        np.copyto(self._host_in, blob_bchw.astype(self._in_dtype).ravel())
        if self._cudart is not None:
            self._cudart.memcpy_htod_async(self._dev_in, self._host_in, self._stream)
            self._context.execute_async_v2(bindings=self._bindings, stream_handle=int(self._stream.value))
            self._cudart.memcpy_dtoh_async(self._host_out, self._dev_out, self._stream)
            self._cudart.synchronize_stream(self._stream)
        else:
            cuda = self._pycuda
            cuda.memcpy_htod_async(self._dev_in, self._host_in, self._stream)
            self._context.execute_async_v2(bindings=self._bindings, stream_handle=self._stream.handle)
            cuda.memcpy_dtoh_async(self._host_out, self._dev_out, self._stream)
            self._stream.synchronize()
        return np.array(self._host_out, dtype=np.float32).reshape(self._out_shape)

    def close(self) -> None:
        if self._cudart is not None:
            for ptr in self._dev_ptrs:
                try:
                    self._cudart.free(ptr)
                except Exception:
                    pass
            self._dev_ptrs = []
            if self._stream is not None:
                try:
                    self._cudart.destroy_stream(self._stream)
                except Exception:
                    pass
                self._stream = None

    def __del__(self) -> None:
        self.close()


class _ONNXStandalonePoseBackend(object):
    """Backend suy luận ONNX độc lập (onnxruntime hoặc OpenCV cv2.dnn — 0 cần ultralytics hay torch!)."""

    def __init__(self, onnx_path: str) -> None:
        self._ort_sess = None
        self._ort_in_name = ""
        self._cv_net = None

        try:
            import onnxruntime as ort  # type: ignore

            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            self._ort_sess = ort.InferenceSession(onnx_path, providers=providers or ["CPUExecutionProvider"])
            self._ort_in_name = self._ort_sess.get_inputs()[0].name
        except Exception:
            try:
                cv2.setNumThreads(min(8, max(4, int(os.cpu_count() or 4))))
            except Exception:
                pass
            net = cv2.dnn.readNetFromONNX(onnx_path)
            try:
                if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
            except Exception:
                pass
            self._cv_net = net

    def infer_raw(self, blob_bchw: np.ndarray) -> np.ndarray:
        if self._ort_sess is not None:
            return self._ort_sess.run(None, {self._ort_in_name: blob_bchw})[0]
        if cv2.getNumThreads() <= 1:
            try:
                cv2.setNumThreads(min(8, max(4, int(os.cpu_count() or 4))))
            except Exception:
                pass
        self._cv_net.setInput(blob_bchw)
        return self._cv_net.forward()


class PoseTrackerEngine(object):
    """Wrapper thống nhất đa Backend (TensorRT FP16 / ONNX / Ultralytics) + ByteTrack hai tầng."""

    def __init__(
        self,
        weights_path: str,
        tracker_config: str = "bytetrack.yaml",
        det_conf_thresh: float = 0.25,
        device: Optional[str] = None,
        load_model: bool = True,
        prefer_edge_runtime: bool = False,
    ) -> None:
        self._weights_path = str(weights_path)
        self._tracker_config = tracker_config
        self._det_conf = float(det_conf_thresh)
        self._device = device
        self._model_ultra = None
        self._edge_backend = None
        self._backend_type = "unloaded"
        self._fallback = IoUTrackerFallback()

        if load_model:
            self._init_backend(prefer_edge_runtime=prefer_edge_runtime)

    def _init_backend(self, prefer_edge_runtime: bool = False) -> None:
        p = Path(self._weights_path)
        trt_cand = p if p.suffix == ".engine" else p.with_suffix(".engine")
        onnx_cand = p if p.suffix == ".onnx" else p.with_suffix(".onnx")

        # 1. Nếu chỉ định trực tiếp .engine hoặc trên Jetson đã biên dịch sẵn .engine -> ưu tiên TensorRT!
        if p.suffix == ".engine" or (trt_cand.exists() and (prefer_edge_runtime or os.path.exists("/etc/nv_tegra_release"))):
            try:
                self._edge_backend = _TensorRT8PoseBackend(str(trt_cand))
                self._backend_type = "tensorrt_fp16"
                return
            except Exception as exc:
                if onnx_cand.exists():
                    print("[WARN] Không nạp được TensorRT engine ({}): {}. Tự chuyển sang ONNX.".format(trt_cand.name, exc))
                elif p.suffix == ".engine":
                    raise

        # 2. Nếu chỉ định trực tiếp .onnx hoặc prefer_edge_runtime -> chạy thẳng ONNX + ByteTrack NumPy!
        if p.suffix == ".onnx" or prefer_edge_runtime:
            if onnx_cand.exists():
                self._edge_backend = _ONNXStandalonePoseBackend(str(onnx_cand))
                self._backend_type = "onnx_standalone"
                return

        # 3. Thử nạp Ultralytics (.pt) trên PC; nếu máy không cài ultralytics (như Jetson Python 3.6) -> tự chuyển sang ONNX!
        try:
            from ultralytics import YOLO  # type: ignore

            os.makedirs(os.path.dirname(os.path.abspath(self._weights_path)), exist_ok=True)
            self._model_ultra = YOLO(self._weights_path)
            self._backend_type = "ultralytics_pt"
        except Exception:
            if trt_cand.exists():
                self._edge_backend = _TensorRT8PoseBackend(str(trt_cand))
                self._backend_type = "tensorrt_fp16"
            elif onnx_cand.exists():
                self._edge_backend = _ONNXStandalonePoseBackend(str(onnx_cand))
                self._backend_type = "onnx_standalone"
            else:
                raise RuntimeError(
                    "Không tìm thấy ultralytics cho .pt và chưa có file .engine/.onnx tại {}".format(self._weights_path)
                )

    @property
    def backend_type(self) -> str:
        return self._backend_type

    @property
    def det_conf(self) -> float:
        return self._det_conf

    def set_det_conf(self, conf: float) -> None:
        self._det_conf = float(max(0.05, min(0.95, conf)))

    def reset(self) -> None:
        self._fallback.reset()
        if self._model_ultra is not None and hasattr(self._model_ultra, "predictor") and self._model_ultra.predictor is not None:
            self._model_ultra.predictor.trackers = []

    def infer_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        precomputed_dets: Optional[Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, float]]] = None,
    ) -> List[TrackedPerson]:
        if precomputed_dets is not None:
            return self._fallback.update(precomputed_dets, timestamp_sec, high_conf_thresh=self._det_conf)

        if self._edge_backend is not None:
            orig_h, orig_w = frame_bgr.shape[:2]
            padded, scale, pad_l, pad_t = letterbox_pose_image(frame_bgr, net_w=640, net_h=384)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, :, :, :])
            raw_out = self._edge_backend.infer_raw(blob)
            # Giải mã tới ngưỡng sàn thấp 0.14 để Tầng 2 của ByteTrack cứu các track bị nhòe/IR tối!
            low_q = min(0.14, self._det_conf)
            dets = decode_yolov8_pose_tensor(raw_out, low_q, 0.45, scale, pad_l, pad_t, orig_w, orig_h)
            return self._fallback.update(dets, timestamp_sec, high_conf_thresh=self._det_conf)

        if self._model_ultra is None:
            return []

        kwargs = dict(
            persist=True,
            tracker=self._tracker_config,
            conf=self._det_conf,
            verbose=False,
        )
        if self._device is not None:
            kwargs["device"] = self._device

        results = self._model_ultra.track(frame_bgr, **kwargs)
        if not results:
            return []
        r0 = results[0]
        if r0.boxes is None or r0.keypoints is None:
            return []

        boxes = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        kps = r0.keypoints.data.cpu().numpy()

        if r0.boxes.id is not None:
            tids = r0.boxes.id.int().cpu().numpy()
            tracked = []  # type: List[TrackedPerson]
            for i in range(len(boxes)):
                if kps[i].shape[0] != COCO_NUM_KEYPOINTS:
                    continue
                b = boxes[i]
                tracked.append(
                    TrackedPerson(
                        track_id=int(tids[i]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        keypoints_xyc=kps[i].astype(np.float32),
                        det_conf=float(confs[i]),
                        timestamp_sec=timestamp_sec,
                    )
                )
            return tracked

        raw = [
            ((float(boxes[i][0]), float(boxes[i][1]), float(boxes[i][2]), float(boxes[i][3])), kps[i].astype(np.float32), float(confs[i]))
            for i in range(len(boxes))
            if kps[i].shape[0] == COCO_NUM_KEYPOINTS
        ]
        return self._fallback.update(raw, timestamp_sec, high_conf_thresh=self._det_conf)
