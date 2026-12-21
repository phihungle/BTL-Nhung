#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đọc luồng video độ trễ thấp từ camera RTSP EZVIZ C6N Pro 2K (ưu tiên GStreamer NVDEC
H.264/H.265 trên Jetson Nano, fallback FFMPEG trên PC), webcam USB (--source 0) hoặc file MP4.
"""

import os
import platform
import threading
import time
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


def build_ezviz_rtsp_url(cam_ip: str, verify_code: str, substream: bool = True, port: int = 554) -> str:
    """Tạo đường dẫn RTSP chuẩn cho Camera EZVIZ C6N Pro 2K 3MP (mã 6 chữ in hoa dưới đáy cam)."""
    channel = "102" if substream else "101"
    return "rtsp://admin:{}@{}:{}/Streaming/Channels/{}".format(
        verify_code.strip(), cam_ip.strip(), int(port), channel
    )


def is_jetson_gstreamer_available() -> bool:
    """Kiểm tra có đang chạy trên bo mạch NVIDIA Jetson với OpenCV biên dịch sẵn GStreamer=YES hay không."""
    is_tegra = os.path.exists("/etc/nv_tegra_release") or ("aarch64" in platform.machine().lower())
    if not is_tegra:
        return False
    try:
        bi = cv2.getBuildInformation()
        return ("GStreamer:" in bi) and ("YES" in bi.split("GStreamer:")[1].splitlines()[0])
    except Exception:
        return False


def build_jetson_nvdec_gstreamer_pipelines(rtsp_url: str, width: int = 640, height: int = 360) -> List[str]:
    """
    Sinh danh sách pipeline GStreamer giải mã cứng NVDEC trên Jetson Nano (L4T R32.7.5):
    - Thử H.264 trước (luồng phụ /102 phổ biến) và H.265/HEVC ngay sau (mặc định của EZVIZ C6N Pro 2K),
      cùng với uridecodebin tự nhận diện codec làm phương án thứ 3.
    """
    w = max(2, int(width))
    h = max(2, int(height))
    return [
        (
            "rtspsrc location=\"{url}\" protocols=tcp latency=80 ! "
            "rtph264depay ! h264parse ! nvv4l2decoder enable-max-performance=1 ! "
            "nvvidconv ! video/x-raw,width={w},height={h},format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
        ).format(url=rtsp_url, w=w, h=h),
        (
            "rtspsrc location=\"{url}\" protocols=tcp latency=80 ! "
            "rtph265depay ! h265parse ! nvv4l2decoder enable-max-performance=1 ! "
            "nvvidconv ! video/x-raw,width={w},height={h},format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
        ).format(url=rtsp_url, w=w, h=h),
        (
            "uridecodebin uri=\"{url}\" source::latency=80 ! "
            "nvvidconv ! video/x-raw,width={w},height={h},format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
        ).format(url=rtsp_url, w=w, h=h),
    ]


def resize_frame_aspect_safe(img: np.ndarray, target_w: int, target_h: int, preserve_aspect: bool = True) -> np.ndarray:
    """Thu phóng ảnh giữ nguyên tỷ lệ khung hình gốc (2304×1296 16:9 -> 640×360, 640×480 4:3 -> 640×480)."""
    src_h, src_w = img.shape[:2]
    if src_w <= 0 or src_h <= 0:
        return img
    if not preserve_aspect:
        if src_w == target_w and src_h == target_h:
            return img
        return cv2.resize(img, (target_w, target_h))

    if src_w == target_w:
        return img
    scale = float(target_w) / float(src_w)
    out_h = max(2, int(round(src_h * scale / 2.0)) * 2)
    return cv2.resize(img, (target_w, out_h))


class FramePacer(object):
    """Giữ tốc độ vòng lặp suy luận ổn định đúng chu kỳ 1 / target_fps (66.67 ms ở 15 FPS)."""

    def __init__(self, target_fps: float = 15.0) -> None:
        if target_fps <= 0.0:
            raise ValueError("target_fps phải > 0")
        self._period = 1.0 / float(target_fps)
        self._next_t = time.monotonic()

    def wait(self) -> float:
        now = time.monotonic()
        self._next_t += self._period
        rem = self._next_t - now
        if rem > 0.0:
            time.sleep(rem)
        elif rem < -self._period:
            self._next_t = now
        return time.monotonic()


class LowLatencyVideoStream(object):
    """Đọc luồng video đa luồng xóa trễ đệm cho RTSP EZVIZ (NVDEC GStreamer / FFMPEG) hoặc file MP4."""

    def __init__(
        self,
        source: Union[str, int],
        width: int = 640,
        height: int = 360,
        ffmpeg_opts: str = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
        preserve_aspect: bool = True,
        prefer_jetson_nvdec: bool = True,
        target_fps: float = 15.0,
    ) -> None:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_opts
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())
        self._source = source
        self._w = int(width)
        self._h = int(height)
        self._preserve_aspect = bool(preserve_aspect)
        self._prefer_nvdec = bool(prefer_jetson_nvdec)
        self._target_fps = max(1.0, float(target_fps))
        self._is_live = isinstance(source, int) or (isinstance(source, str) and source.startswith("rtsp://"))
        self._cap = None  # type: Optional[cv2.VideoCapture]
        self._backend_name = "NONE"
        self._frame = None  # type: Optional[np.ndarray]
        self._frame_ts = 0.0
        self._frame_seq = 0
        self._last_read_seq = -1
        self._stalled = False
        self._t0_live = 0.0
        self._file_fps = 15.0
        self._file_stride = 1
        self._file_idx = 0
        self._ok = False
        self._lock = threading.Lock()
        self._running = False
        self._thread = None  # type: Optional[threading.Thread]

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def is_stalled(self) -> bool:
        return self._stalled

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def source_fps(self) -> float:
        return self._file_fps / max(1, self._file_stride)

    @property
    def file_stride(self) -> int:
        return self._file_stride

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if isinstance(self._source, str) and self._source.startswith("rtsp://"):
            if self._prefer_nvdec and is_jetson_gstreamer_available():
                for idx, gst_pipe in enumerate(build_jetson_nvdec_gstreamer_pipelines(self._source, self._w, self._h)):
                    cap_gst = cv2.VideoCapture(gst_pipe, cv2.CAP_GSTREAMER)
                    if cap_gst is not None and cap_gst.isOpened():
                        self._backend_name = "JETSON_GSTREAMER_NVDEC_{}".format(idx + 1)
                        return cap_gst
            cap = cv2.VideoCapture(self._source, cv2.CAP_FFMPEG)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._backend_name = "FFMPEG_LOW_DELAY"
                return cap
            return None

        if isinstance(self._source, int) and os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
            cap_ds = cv2.VideoCapture(self._source, cv2.CAP_DSHOW)
            if cap_ds is not None and cap_ds.isOpened():
                cap_ds.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap_ds.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap_ds.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self._backend_name = "WINDOWS_DSHOW_CAM"
                return cap_ds

        cap = cv2.VideoCapture(self._source)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._backend_name = "OPENCV_FILE_OR_CAM"
            return cap
        return None

    def start(self) -> bool:
        self._cap = self._open_capture()
        if self._cap is None:
            return False

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= raw_fps <= 240.0:
            self._file_fps = raw_fps
        if (not self._is_live) and self._file_fps >= (1.6 * self._target_fps):
            self._file_stride = max(1, int(round(self._file_fps / self._target_fps)))
        else:
            self._file_stride = 1
        self._file_idx = 0

        if self._is_live:
            self._t0_live = time.monotonic()
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return True

    def _loop(self) -> None:
        fail_streak = 0
        while self._running:
            if self._cap is None:
                time.sleep(0.25)
                self._cap = self._open_capture()
                continue
            ret, img = self._cap.read()
            if not ret or img is None:
                fail_streak += 1
                if fail_streak >= 30:
                    self._cap.release()
                    self._cap = self._open_capture()
                    fail_streak = 0
                else:
                    time.sleep(0.01)
                continue

            fail_streak = 0
            ts_rel = time.monotonic() - self._t0_live
            resized = resize_frame_aspect_safe(img, self._w, self._h, self._preserve_aspect)
            with self._lock:
                self._frame = resized
                self._frame_ts = ts_rel
                self._frame_seq += 1
                self._ok = True

    def read_timed(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Trả về (ok, frame_bgr, timestamp_sec_chuan_xac)."""
        if not self._is_live:
            if self._cap is None:
                return (False, None, 0.0)
            ret, img = self._cap.read()
            if not ret or img is None:
                return (False, None, 0.0)
            t_sec = self._file_idx / max(self._file_fps, 1.0)
            self._file_idx += self._file_stride
            for _ in range(self._file_stride - 1):
                if not self._cap.grab():
                    break
            resized = resize_frame_aspect_safe(img, self._w, self._h, self._preserve_aspect)
            return (True, resized, t_sec)

        deadline = time.monotonic() + 0.50
        while time.monotonic() < deadline:
            with self._lock:
                if self._ok and self._frame is not None and self._frame_seq != self._last_read_seq:
                    self._last_read_seq = self._frame_seq
                    self._stalled = False
                    return (True, self._frame.copy(), self._frame_ts)
            time.sleep(0.005)

        self._stalled = True
        return (False, None, time.monotonic() - self._t0_live)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, img, _ = self.read_timed()
        return (ok, img)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
