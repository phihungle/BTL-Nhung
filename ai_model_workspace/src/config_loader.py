#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ nạp cấu hình tĩnh bất biến từ configs/fall_ai_config.yaml.
Tương thích hoàn toàn từ Python 3.6.9 (NVIDIA Jetson Nano JetPack 4.6.5) tới Python 3.14+ (PC),
không phụ thuộc thư viện dataclasses (PEP 557 Python 3.7+) hay cú pháp union 3.10+.
"""

from pathlib import Path
from typing import Any, List, Optional, Tuple, Union
import yaml


class _ImmutableConfig(object):
    """Lớp cơ sở cấu hình bất biến nhẹ, hỗ trợ copy_with() thay thế dataclasses.replace trên Python 3.6+."""

    _FIELDS = ()  # type: Tuple[str, ...]

    def _lock(self) -> None:
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, key: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            raise AttributeError("Cấu hình là bất biến (frozen), hãy dùng copy_with() để tạo bản sao.")
        object.__setattr__(self, key, value)

    def copy_with(self, **overrides: Any):
        kwargs = {k: getattr(self, k) for k in self._FIELDS}
        for k, v in overrides.items():
            if k not in kwargs:
                raise TypeError("Trường cấu hình không hợp lệ: {}".format(k))
            kwargs[k] = v
        return self.__class__(**kwargs)

    def __repr__(self) -> str:
        inner = ", ".join("{}={!r}".format(k, getattr(self, k)) for k in self._FIELDS)
        return "{}({})".format(self.__class__.__name__, inner)


class CameraConfig(_ImmutableConfig):
    _FIELDS = (
        "camera_model",
        "rtsp_substream_template",
        "rtsp_mainstream_template",
        "target_fps",
        "frame_width",
        "frame_height",
        "preserve_aspect_ratio",
        "enable_night_ir_enhancer",
        "enable_ptz_ego_guard",
        "ffmpeg_low_delay_opts",
        "prefer_jetson_gstreamer_nvdec",
    )

    def __init__(
        self,
        camera_model: str,
        rtsp_substream_template: str,
        rtsp_mainstream_template: str,
        target_fps: float,
        frame_width: int,
        frame_height: int,
        preserve_aspect_ratio: bool,
        enable_night_ir_enhancer: bool,
        enable_ptz_ego_guard: bool,
        ffmpeg_low_delay_opts: str,
        prefer_jetson_gstreamer_nvdec: bool = True,
    ) -> None:
        self.camera_model = camera_model
        self.rtsp_substream_template = rtsp_substream_template
        self.rtsp_mainstream_template = rtsp_mainstream_template
        self.target_fps = target_fps
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.enable_night_ir_enhancer = enable_night_ir_enhancer
        self.enable_ptz_ego_guard = enable_ptz_ego_guard
        self.ffmpeg_low_delay_opts = ffmpeg_low_delay_opts
        self.prefer_jetson_gstreamer_nvdec = prefer_jetson_gstreamer_nvdec
        self._lock()


class ModelConfig(_ImmutableConfig):
    _FIELDS = (
        "pose_weights",
        "pose_onnx_weights",
        "pose_trt_engine",
        "tcn_numpy_weights",
        "hybrid_json_weights",
        "tracker_config",
        "det_conf_thresh",
        "kp_conf_min",
    )

    def __init__(
        self,
        pose_weights: str,
        tracker_config: str,
        det_conf_thresh: float,
        kp_conf_min: float,
        pose_onnx_weights: str = "",
        pose_trt_engine: str = "",
        tcn_numpy_weights: str = "",
        hybrid_json_weights: str = "",
    ) -> None:
        self.pose_weights = pose_weights
        self.pose_onnx_weights = pose_onnx_weights
        self.pose_trt_engine = pose_trt_engine
        self.tcn_numpy_weights = tcn_numpy_weights
        self.hybrid_json_weights = hybrid_json_weights
        self.tracker_config = tracker_config
        self.det_conf_thresh = det_conf_thresh
        self.kp_conf_min = kp_conf_min
        self._lock()


class KinematicsFSMConfig(_ImmutableConfig):
    _FIELDS = (
        "history_max_frames",
        "drop_velocity_window_frames",
        "v_fall_thresh",
        "omega_fall_deg_per_sec",
        "impact_memory_sec",
        "torso_angle_lying_deg",
        "aspect_ratio_lying",
        "immobility_eps",
        "t_lie_sec",
        "lying_grace_sec",
        "torso_angle_up_deg",
        "aspect_ratio_up",
        "t_up_sec",
        "track_stale_timeout_sec",
        "bed_exclusion_polygons",
    )

    def __init__(
        self,
        history_max_frames: int,
        drop_velocity_window_frames: int,
        v_fall_thresh: float,
        omega_fall_deg_per_sec: float,
        impact_memory_sec: float,
        torso_angle_lying_deg: float,
        aspect_ratio_lying: float,
        immobility_eps: float,
        t_lie_sec: float,
        lying_grace_sec: float,
        torso_angle_up_deg: float,
        aspect_ratio_up: float,
        t_up_sec: float,
        track_stale_timeout_sec: float,
        bed_exclusion_polygons: Tuple[Tuple[Tuple[float, float], ...], ...],
    ) -> None:
        self.history_max_frames = history_max_frames
        self.drop_velocity_window_frames = drop_velocity_window_frames
        self.v_fall_thresh = v_fall_thresh
        self.omega_fall_deg_per_sec = omega_fall_deg_per_sec
        self.impact_memory_sec = impact_memory_sec
        self.torso_angle_lying_deg = torso_angle_lying_deg
        self.aspect_ratio_lying = aspect_ratio_lying
        self.immobility_eps = immobility_eps
        self.t_lie_sec = t_lie_sec
        self.lying_grace_sec = lying_grace_sec
        self.torso_angle_up_deg = torso_angle_up_deg
        self.aspect_ratio_up = aspect_ratio_up
        self.t_up_sec = t_up_sec
        self.track_stale_timeout_sec = track_stale_timeout_sec
        self.bed_exclusion_polygons = bed_exclusion_polygons
        self._lock()


class SPIProtocolConfig(_ImmutableConfig):
    _FIELDS = (
        "frame_size",
        "mosi_sof",
        "mosi_eof",
        "miso_sof",
        "miso_eof",
        "crc8_poly",
        "crc8_init",
        "cmd_heartbeat",
        "cmd_fall_confirmed",
        "cmd_person_up",
    )

    def __init__(
        self,
        frame_size: int,
        mosi_sof: int,
        mosi_eof: int,
        miso_sof: int,
        miso_eof: int,
        crc8_poly: int,
        crc8_init: int,
        cmd_heartbeat: int,
        cmd_fall_confirmed: int,
        cmd_person_up: int,
    ) -> None:
        self.frame_size = frame_size
        self.mosi_sof = mosi_sof
        self.mosi_eof = mosi_eof
        self.miso_sof = miso_sof
        self.miso_eof = miso_eof
        self.crc8_poly = crc8_poly
        self.crc8_init = crc8_init
        self.cmd_heartbeat = cmd_heartbeat
        self.cmd_fall_confirmed = cmd_fall_confirmed
        self.cmd_person_up = cmd_person_up
        self._lock()


class FallAIConfig(_ImmutableConfig):
    _FIELDS = ("seed", "workspace_root", "camera", "model", "kinematics", "spi")

    def __init__(
        self,
        seed: int,
        workspace_root: Path,
        camera: CameraConfig,
        model: ModelConfig,
        kinematics: KinematicsFSMConfig,
        spi: SPIProtocolConfig,
    ) -> None:
        self.seed = seed
        self.workspace_root = workspace_root
        self.camera = camera
        self.model = model
        self.kinematics = kinematics
        self.spi = spi
        self._lock()


def clone_cfg(obj: _ImmutableConfig, **overrides: Any):
    """Hàm tiện ích thay thế dataclasses.replace() chạy trên mọi phiên bản Python 3.6+."""
    return obj.copy_with(**overrides)


def load_fall_ai_config(config_path: Optional[Union[str, Path]] = None) -> FallAIConfig:
    """Đọc và kiểm tra tính hợp lệ của file cấu hình YAML."""
    ws_root = Path(__file__).resolve().parent.parent
    cfg_file = Path(config_path) if config_path is not None else (ws_root / "configs" / "fall_ai_config.yaml")
    with open(str(cfg_file), "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cam_raw = raw["camera"]
    mdl_raw = raw["model"]
    kin_raw = raw["kinematics_fsm"]
    spi_raw = raw["spi_protocol"]

    t_lie = float(kin_raw["t_lie_sec"])
    if not (2.0 <= t_lie <= 5.0):
        raise ValueError("t_lie_sec={} nằm ngoài dải [2.0, 5.0] giây của FR-01 SPEC.".format(t_lie))

    polys = []  # type: List[Tuple[Tuple[float, float], ...]]
    for poly in kin_raw.get("bed_exclusion_polygons", []) or []:
        polys.append(tuple((float(pt[0]), float(pt[1])) for pt in poly))

    pose_pt_abs = str((ws_root / mdl_raw["pose_weights"]).resolve())
    default_onnx = str(Path(pose_pt_abs).with_suffix(".onnx"))
    default_engine = str(Path(pose_pt_abs).with_suffix(".engine"))
    pose_onnx = str((ws_root / mdl_raw["pose_onnx_weights"]).resolve()) if mdl_raw.get("pose_onnx_weights") else default_onnx
    pose_trt = str((ws_root / mdl_raw["pose_trt_engine"]).resolve()) if mdl_raw.get("pose_trt_engine") else default_engine
    tcn_npz = str((ws_root / mdl_raw.get("tcn_numpy_weights", "models/checkpoints/causal_fall_tcn_gen5.npz")).resolve())
    hyb_json = str((ws_root / mdl_raw.get("hybrid_json_weights", "models/checkpoints/hybrid_gen3_multidomain.json")).resolve())

    return FallAIConfig(
        seed=int(raw.get("seed", 42)),
        workspace_root=ws_root,
        camera=CameraConfig(
            camera_model=str(cam_raw.get("camera_model", "Generic RTSP IP Camera")),
            rtsp_substream_template=str(cam_raw.get("rtsp_substream_template", "")),
            rtsp_mainstream_template=str(cam_raw.get("rtsp_mainstream_template", "")),
            target_fps=float(cam_raw["target_fps"]),
            frame_width=int(cam_raw["frame_width"]),
            frame_height=int(cam_raw["frame_height"]),
            preserve_aspect_ratio=bool(cam_raw.get("preserve_aspect_ratio", True)),
            enable_night_ir_enhancer=bool(cam_raw.get("enable_night_ir_enhancer", True)),
            enable_ptz_ego_guard=bool(cam_raw.get("enable_ptz_ego_guard", True)),
            ffmpeg_low_delay_opts=str(cam_raw["ffmpeg_low_delay_opts"]),
            prefer_jetson_gstreamer_nvdec=bool(cam_raw.get("prefer_jetson_gstreamer_nvdec", True)),
        ),
        model=ModelConfig(
            pose_weights=pose_pt_abs,
            pose_onnx_weights=pose_onnx,
            pose_trt_engine=pose_trt,
            tcn_numpy_weights=tcn_npz,
            hybrid_json_weights=hyb_json,
            tracker_config=str(mdl_raw["tracker_config"]),
            det_conf_thresh=float(mdl_raw["det_conf_thresh"]),
            kp_conf_min=float(mdl_raw["kp_conf_min"]),
        ),
        kinematics=KinematicsFSMConfig(
            history_max_frames=int(kin_raw["history_max_frames"]),
            drop_velocity_window_frames=int(kin_raw["drop_velocity_window_frames"]),
            v_fall_thresh=float(kin_raw["v_fall_thresh"]),
            omega_fall_deg_per_sec=float(kin_raw["omega_fall_deg_per_sec"]),
            impact_memory_sec=float(kin_raw["impact_memory_sec"]),
            torso_angle_lying_deg=float(kin_raw["torso_angle_lying_deg"]),
            aspect_ratio_lying=float(kin_raw["aspect_ratio_lying"]),
            immobility_eps=float(kin_raw["immobility_eps"]),
            t_lie_sec=t_lie,
            lying_grace_sec=float(kin_raw.get("lying_grace_sec", 0.35)),
            torso_angle_up_deg=float(kin_raw["torso_angle_up_deg"]),
            aspect_ratio_up=float(kin_raw["aspect_ratio_up"]),
            t_up_sec=float(kin_raw["t_up_sec"]),
            track_stale_timeout_sec=float(kin_raw["track_stale_timeout_sec"]),
            bed_exclusion_polygons=tuple(polys),
        ),
        spi=SPIProtocolConfig(
            frame_size=int(spi_raw["frame_size"]),
            mosi_sof=int(spi_raw["mosi_sof"]),
            mosi_eof=int(spi_raw["mosi_eof"]),
            miso_sof=int(spi_raw["miso_sof"]),
            miso_eof=int(spi_raw["miso_eof"]),
            crc8_poly=int(spi_raw["crc8_poly"]),
            crc8_init=int(spi_raw["crc8_init"]),
            cmd_heartbeat=int(spi_raw["cmd_heartbeat"]),
            cmd_fall_confirmed=int(spi_raw["cmd_fall_confirmed"]),
            cmd_person_up=int(spi_raw["cmd_person_up"]),
        ),
    )
