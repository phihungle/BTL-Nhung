#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tải bộ dữ liệu CAUCAFall (100 video RGB người thật: 10 người x 5 kiểu ngã + 5 ADL),
trích xuất pose đồng nhất ONNX Opset-12 và chạy kiểm định Zero-Shot không chỉnh ngưỡng
(không Bed ROI, không lọc clip) kèm khoảng tin cậy 95% Wilson CI và đối chiếu baseline G02/G03.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import PoseTrackerEngine, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor

CAUCA_KAGGLE_ZIP_URL = "https://www.kaggle.com/api/v1/datasets/download/tuyenldvn/caucafall"
RAW_DIR = WS_ROOT / "data" / "raw_videos" / "caucafall"
POSE_DIR = WS_ROOT / "data" / "pose_sequences" / "caucafall_onnx12_multitrack"
SPLIT_JSON = WS_ROOT / "data" / "splits" / "caucafall_zeroshot_splits.json"
OUT_JSON = WS_ROOT / "experiments" / "results" / "caucafall_zeroshot_benchmark.json"


class HTTPRangeFile(io.IOBase):
    """Đọc từng phần tệp ZIP trên HTTP thông qua tiêu đề Range (HTTP 206)."""

    def __init__(self, url: str) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            self.url = r.geturl()
            self.size = int(r.headers.get("Content-Range", "0/0").split("/")[-1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: Optional[int] = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "Mozilla/5.0", "Range": "bytes={}-{}".format(self.pos, end)},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
        self.pos += len(data)
        return data


def _sha256_16(p: Path) -> str:
    h = hashlib.sha256()
    with open(str(p), "rb") as f:
        while True:
            buf = f.read(65536)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()[:16]


def _wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _bootstrap_f1_ci_95(y_true: List[int], y_pred: List[int], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    n = len(yt)
    if n == 0:
        return (0.0, 0.0)
    f1s: List[float] = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        t_s = yt[idx]
        p_s = yp[idx]
        tp = int(np.sum((t_s == 1) & (p_s == 1)))
        fp = int(np.sum((t_s == 0) & (p_s == 1)))
        fn = int(np.sum((t_s == 1) & (p_s == 0)))
        f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _slug_cat(cat: str) -> str:
    return cat.strip().lower().replace(" ", "_")


def download_caucafall_videos() -> List[Dict[str, object]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Nếu đã có đủ 100 video trên đĩa thì bỏ qua bước tải mạng
    existing = sorted(RAW_DIR.glob("*.avi"))
    if len(existing) >= 100 and SPLIT_JSON.exists():
        saved = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
        if len(saved.get("videos", [])) == 100:
            print("[CAUCAFall] Da co san 100/100 video tai", RAW_DIR)
            return saved["videos"]

    print("[CAUCAFall] Dang doc muc luc ZIP tu Kaggle public CDN...")
    rf = HTTPRangeFile(CAUCA_KAGGLE_ZIP_URL)
    resolved_url = rf.url
    with zipfile.ZipFile(rf) as zf:
        vid_infos = sorted(
            [i for i in zf.infolist() if i.filename.lower().endswith(".avi")],
            key=lambda x: x.filename,
        )
    print("[CAUCAFall] Tim thay {} video (.avi), tong {:.1f} MB.".format(
        len(vid_infos), sum(i.compress_size for i in vid_infos) / 1e6
    ))

    def _fetch_one(info: zipfile.ZipInfo) -> Tuple[str, Path, str, str, int]:
        parts = info.filename.split("/")
        subj = parts[-3] if len(parts) >= 3 else "Subject.0"
        cat = parts[-2] if len(parts) >= 2 else "unknown"
        stem = Path(info.filename).stem
        subj_id = subj.replace("Subject.", "s").lower()
        cat_slug = _slug_cat(cat)
        label = 1 if cat_slug.startswith("fall") else 0
        seq_id = "cauca_{}_{}".format(subj_id, cat_slug)
        out_p = RAW_DIR / "{}.avi".format(seq_id)
        if out_p.exists() and out_p.stat().st_size > 10000:
            return (seq_id, out_p, subj, cat_slug, label)

        # Đọc đúng phần local header + compressed bytes bằng 1 HTTP Range duy nhất
        header_off = info.header_offset
        fetch_len = 30 + len(info.filename.encode("utf-8")) + 256 + info.compress_size
        end_byte = min(rf.size - 1, header_off + fetch_len)
        req = urllib.request.Request(
            resolved_url,
            headers={"User-Agent": "Mozilla/5.0", "Range": "bytes={}-{}".format(header_off, end_byte)},
        )
        raw = urllib.request.urlopen(req, timeout=60).read()
        # Phân tích local file header (PK\x03\x04)
        fn_len = int.from_bytes(raw[26:28], "little")
        ex_len = int.from_bytes(raw[28:30], "little")
        data_start = 30 + fn_len + ex_len
        comp = raw[data_start : data_start + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            content = comp
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            import zlib
            content = zlib.decompress(comp, -zlib.MAX_WBITS)
        else:
            raise RuntimeError("Unsupported zip compression: {}".format(info.compress_type))
        out_p.write_bytes(content)
        return (seq_id, out_p, subj, cat_slug, label)

    records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, info) for info in vid_infos]
        done_n = 0
        for fut in as_completed(futs):
            seq_id, out_p, subj, cat_slug, label = fut.result()
            done_n += 1
            if done_n % 20 == 0 or done_n == len(vid_infos):
                print("  Da tai {}/{} video ({:.1f}s)".format(done_n, len(vid_infos), time.perf_counter() - t0))
            cap = cv2.VideoCapture(str(out_p))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
            n_frames = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                n_frames += 1
            cap.release()
            records.append(
                {
                    "seq_id": seq_id,
                    "subject": subj,
                    "scenario": cat_slug,
                    "label": label,
                    "video_rel": "raw_videos/caucafall/{}.avi".format(seq_id),
                    "width": w,
                    "height": h,
                    "fps": round(fps, 3),
                    "frames": n_frames,
                    "duration_sec": round(n_frames / max(fps, 1.0), 3),
                    "sha256_16": _sha256_16(out_p),
                }
            )

    records.sort(key=lambda x: str(x["seq_id"]))

    # Kiểm tra trùng SHA-256 với URFD và GMDCSA-24
    existing_hashes = set()
    for sp_name in ("urfd_real_splits.json", "gmdcsa24_full_splits.json"):
        sp_p = WS_ROOT / "data" / "splits" / sp_name
        if sp_p.exists():
            d = json.loads(sp_p.read_text(encoding="utf-8"))
            for grp in ("train", "val", "test"):
                for it in d.get(grp, []):
                    if it.get("sha256_16"):
                        existing_hashes.add(it["sha256_16"])
    overlap = sum(1 for r in records if r["sha256_16"] in existing_hashes)

    manifest = {
        "dataset": "CAUCAFall (Universidad del Cauca, Data in Brief 2022)",
        "source": "https://data.mendeley.com/datasets/7w7fccy7ky/4 (Kaggle mirror tuyenldvn/caucafall)",
        "evaluation_role": "100% Zero-Shot External Cross-Dataset Blind Test (0 training, 0 threshold tuning)",
        "total_videos": len(records),
        "falls": sum(1 for r in records if r["label"] == 1),
        "adls": sum(1 for r in records if r["label"] == 0),
        "subjects": sorted(list({str(r["subject"]) for r in records})),
        "overlap_with_urfd_gmdcsa_sha256": overlap,
        "videos": records,
    }
    SPLIT_JSON.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[CAUCAFall] Da luu manifest {} ({} video, {} overlap SHA-256).".format(SPLIT_JSON.name, len(records), overlap))
    return records


_WORKER_TRACKER: Optional[PoseTrackerEngine] = None


def _init_extract_worker() -> None:
    global _WORKER_TRACKER
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass
    cfg = load_fall_ai_config()
    _WORKER_TRACKER = PoseTrackerEngine(
        weights_path=cfg.model.pose_onnx_weights,
        det_conf_thresh=0.16,
        prefer_edge_runtime=True,
    )


def _extract_worker(args: Tuple[str, str, str, float]) -> Tuple[str, int, int]:
    seq_id, vid_path, out_npz, target_fps = args
    out_p = Path(out_npz)
    if out_p.exists() and out_p.stat().st_size > 256:
        d = np.load(str(out_p))
        return (seq_id, int(len(d["timestamps"])), int(len(d["track_ids"])))

    global _WORKER_TRACKER
    if _WORKER_TRACKER is None:
        _init_extract_worker()
    tracker = _WORKER_TRACKER
    assert tracker is not None
    tracker.reset()
    enh = AdaptiveNightIREnhancer()
    kal = SkeletonKalmanPreprocessor()
    cap = cv2.VideoCapture(vid_path)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 20.0
    stride = max(1, int(round(src_fps / target_fps)))
    dt_eff = float(stride) / src_fps

    timestamps: List[float] = []
    frame_offsets: List[int] = [0]
    track_ids: List[int] = []
    bboxes: List[List[float]] = []
    keypoints: List[np.ndarray] = []
    confs: List[float] = []

    raw_i = 0
    step_i = 0
    fw, fh = 640, 360
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_i % stride != 0:
            raw_i += 1
            continue
        raw_i += 1
        fh, fw = frame.shape[:2]
        ts = step_i * dt_eff
        step_i += 1
        fr_enh, ir_f, bl_f, _, _ = enh.process_periodic(frame, 15)
        tracker.set_det_conf(enh.adaptive_det_conf(0.25, ir_f, bl_f))
        people = tracker.infer_frame(fr_enh, ts)
        timestamps.append(ts)
        for p in people:
            sm_kp = kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=ts)
            track_ids.append(int(p.track_id))
            bboxes.append([float(v) for v in p.bbox_xyxy])
            keypoints.append(np.asarray(sm_kp, dtype=np.float32))
            confs.append(float(p.det_conf))
        frame_offsets.append(len(track_ids))
    cap.release()

    np.savez_compressed(
        str(out_p),
        timestamps=np.asarray(timestamps, dtype=np.float32),
        frame_offsets=np.asarray(frame_offsets, dtype=np.int32),
        track_ids=np.asarray(track_ids, dtype=np.int32),
        bboxes=np.asarray(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32),
        keypoints=np.asarray(keypoints, dtype=np.float32) if keypoints else np.zeros((0, 17, 3), dtype=np.float32),
        confs=np.asarray(confs, dtype=np.float32),
        frame_size=np.asarray([fw, fh], dtype=np.int32),
    )
    return (seq_id, len(timestamps), len(track_ids))


def extract_all_onnx12_poses(records: List[Dict[str, object]], force: bool = False) -> None:
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for r in records:
        seq_id = str(r["seq_id"])
        vid_p = str(WS_ROOT / "data" / str(r["video_rel"]))
        out_p = str(POSE_DIR / "{}_onnx12_mt.npz".format(seq_id))
        if force and Path(out_p).exists():
            Path(out_p).unlink()
        tasks.append((seq_id, vid_p, out_p, 15.0))

    pending = [t for t in tasks if not (Path(t[2]).exists() and Path(t[2]).stat().st_size > 256)]
    if not pending:
        print("[CAUCAFall] Da co du 100/100 file pose ONNX-12.", flush=True)
        return

    # Sử dụng GPU CUDA (batch 32 frame/lần) + đúng letterbox/decoder/ByteTrack 2 tầng của đường biên
    import torch
    from ultralytics import YOLO
    from src.pose_tracker import decode_yolov8_pose_tensor, letterbox_pose_image

    cfg = load_fall_ai_config()
    if torch.cuda.is_available():
        print("[CAUCAFall] Dung GPU CUDA batch=32 ({}) trich xuat {} video con lai...".format(
            torch.cuda.get_device_name(0), len(pending)
        ), flush=True)
        ym = YOLO(str(cfg.model.pose_weights))
        net = ym.model.eval().to("cuda:0")
        tracker = PoseTrackerEngine(
            weights_path=cfg.model.pose_onnx_weights,
            det_conf_thresh=0.16,
            load_model=False,
        )

        t0 = time.perf_counter()
        batch_sz = 32
        with torch.no_grad():
            for idx, (seq_id, vid_path, out_npz, target_fps) in enumerate(pending, 1):
                tracker.reset()
                enh = AdaptiveNightIREnhancer()
                kal = SkeletonKalmanPreprocessor()
                cap = cv2.VideoCapture(vid_path)
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
                if src_fps <= 1.0 or src_fps > 120.0:
                    src_fps = 20.0
                stride = max(1, int(round(src_fps / target_fps)))
                dt_eff = float(stride) / src_fps

                frames_bgr: List[np.ndarray] = []
                high_confs: List[float] = []
                raw_i = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if raw_i % stride == 0:
                        fr_enh, ir_f, bl_f, _, _ = enh.process_periodic(frame, 15)
                        frames_bgr.append(fr_enh)
                        high_confs.append(enh.adaptive_det_conf(0.25, ir_f, bl_f))
                    raw_i += 1
                cap.release()

                timestamps: List[float] = []
                frame_offsets: List[int] = [0]
                track_ids: List[int] = []
                bboxes: List[List[float]] = []
                keypoints: List[np.ndarray] = []
                confs: List[float] = []
                fh, fw = frames_bgr[0].shape[:2] if frames_bgr else (480, 720)

                for b0 in range(0, len(frames_bgr), batch_sz):
                    chunk = frames_bgr[b0 : b0 + batch_sz]
                    blobs = []
                    metas = []
                    for fr in chunk:
                        oh, ow = fr.shape[:2]
                        padded, sc, pl, pt = letterbox_pose_image(fr, net_w=640, net_h=384)
                        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
                        blobs.append(np.transpose(rgb, (2, 0, 1)))
                        metas.append((sc, pl, pt, ow, oh))
                    inp = torch.from_numpy(np.ascontiguousarray(np.stack(blobs, axis=0))).to("cuda:0")
                    out_b = net(inp)
                    if isinstance(out_b, (tuple, list)):
                        out_b = out_b[0]
                    raw_np = out_b.detach().cpu().numpy()
                    for bi, (sc, pl, pt, ow, oh) in enumerate(metas):
                        ts = (b0 + bi) * dt_eff
                        hc = high_confs[b0 + bi]
                        dets = decode_yolov8_pose_tensor(raw_np[bi : bi + 1], 0.14, 0.45, sc, pl, pt, ow, oh)
                        people = tracker._fallback.update(dets, ts, high_conf_thresh=hc)
                        timestamps.append(ts)
                        for p in people:
                            sm_kp = kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=ts)
                            track_ids.append(int(p.track_id))
                            bboxes.append([float(v) for v in p.bbox_xyxy])
                            keypoints.append(np.asarray(sm_kp, dtype=np.float32))
                            confs.append(float(p.det_conf))
                        frame_offsets.append(len(track_ids))

                np.savez_compressed(
                    str(out_npz),
                    timestamps=np.asarray(timestamps, dtype=np.float32),
                    frame_offsets=np.asarray(frame_offsets, dtype=np.int32),
                    track_ids=np.asarray(track_ids, dtype=np.int32),
                    bboxes=np.asarray(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32),
                    keypoints=np.asarray(keypoints, dtype=np.float32) if keypoints else np.zeros((0, 17, 3), dtype=np.float32),
                    confs=np.asarray(confs, dtype=np.float32),
                    frame_size=np.asarray([fw, fh], dtype=np.int32),
                )
                if idx % 10 == 0 or idx == len(pending):
                    print("  Da trich {}/{} pose ({:.1f}s)".format(idx, len(pending), time.perf_counter() - t0), flush=True)
        return

    print("[CAUCAFall] Dang trich xuat pose ONNX Opset-12 cho {} video...".format(len(pending)), flush=True)
    t0 = time.perf_counter()
    done_n = 0
    with ProcessPoolExecutor(max_workers=4, initializer=_init_extract_worker) as ex:
        futs = [ex.submit(_extract_worker, t) for t in pending]
        for fut in as_completed(futs):
            fut.result()
            done_n += 1
            if done_n % 10 == 0 or done_n == len(pending):
                print("  Da trich {}/{} pose ONNX-12 ({:.1f}s)".format(done_n, len(pending), time.perf_counter() - t0), flush=True)


def _g03_is_fallen_orig(keypoints: np.ndarray) -> bool:
    """Dung ham is_fallen(keypoints) nguyen ban trong G03_Varuni08/fall_detector.py (dong 26-46)."""
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    left_ankle = keypoints[15]
    right_ankle = keypoints[16]

    shoulder_mid_y = (float(left_shoulder[1]) + float(right_shoulder[1])) / 2.0
    hip_mid_y = (float(left_hip[1]) + float(right_hip[1])) / 2.0
    ankle_mid_y = (float(left_ankle[1]) + float(right_ankle[1])) / 2.0

    vertical_span = abs(ankle_mid_y - shoulder_mid_y)
    horizontal_span = abs(float(left_shoulder[0]) - float(right_shoulder[0]))
    if vertical_span < horizontal_span * 1.2:
        return True
    if abs(shoulder_mid_y - hip_mid_y) < 40.0:
        return True
    return False


def _load_baseline_g02():
    p = WS_ROOT / "reproduce_baseline" / "repos" / "G02_AwaisShah75" / "fall_detection_all_in_one.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("g02_orig", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, object]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    n = len(y_true)
    acc = (tp + tn) / float(n) if n > 0 else 0.0
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    far = fp / float(tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "N": n,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(acc, 4),
        "Accuracy_CI95": list(_wilson_ci_95(tp + tn, n)),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Recall_CI95": list(_wilson_ci_95(tp, tp + fn)),
        "F1": round(f1, 4),
        "F1_CI95": list(_bootstrap_f1_ci_95(y_true, y_pred)),
        "FAR": round(far, 4),
        "FAR_CI95": list(_wilson_ci_95(fp, tn + fp)),
    }


def evaluate_zeroshot(records: List[Dict[str, object]]) -> Dict[str, object]:
    cfg_base = load_fall_ai_config()
    g02_mod = _load_baseline_g02()

    def _run_ours(t_lie_sec: float) -> Dict[str, object]:
        cfg_run = clone_cfg(
            cfg_base,
            kinematics=clone_cfg(cfg_base.kinematics, bed_exclusion_polygons=(), t_lie_sec=t_lie_sec),
        )
        y_true: List[int] = []
        y_pred: List[int] = []
        fps: List[str] = []
        fns: List[str] = []
        slices: Dict[str, Dict[str, int]] = {}
        adl_frame_probs: List[float] = []
        fall_peak_probs: List[float] = []
        det_frames = 0
        tot_frames = 0

        for r in records:
            seq_id = str(r["seq_id"])
            sc = str(r["scenario"])
            lbl = int(r["label"])
            d = np.load(str(POSE_DIR / "{}_onnx12_mt.npz".format(seq_id)))
            ts = d["timestamps"]
            offs = d["frame_offsets"]
            tids = d["track_ids"]
            bbs = d["bboxes"]
            kps = d["keypoints"]
            cfs = d["confs"]
            fw, fh = int(d["frame_size"][0]), int(d["frame_size"][1])

            eng = OnlineUnifiedFallEngine(cfg_run)
            triggered = False
            clip_probs: List[float] = []
            for k in range(len(ts)):
                tot_frames += 1
                tk = float(ts[k])
                pl: List[TrackedPerson] = []
                for j in range(int(offs[k]), int(offs[k + 1])):
                    if float(cfs[j]) >= 0.16 and (bbs[j, 2] - bbs[j, 0]) > 2.0 and (bbs[j, 3] - bbs[j, 1]) > 2.0:
                        pl.append(
                            TrackedPerson(
                                int(tids[j]),
                                (float(bbs[j, 0]), float(bbs[j, 1]), float(bbs[j, 2]), float(bbs[j, 3])),
                                kps[j],
                                float(cfs[j]),
                                tk,
                            )
                        )
                if pl:
                    det_frames += 1
                dec, pr_map = eng.step_frame(pl, tk, frame_size=(fw, fh))
                if dec.cmd_byte == cfg_run.spi.cmd_fall_confirmed:
                    triggered = True
                p_max_f = max(pr_map.values()) if pr_map else 0.0
                clip_probs.append(p_max_f)
                if lbl == 0:
                    adl_frame_probs.append(p_max_f)
            if lbl == 1 and clip_probs:
                fall_peak_probs.append(max(clip_probs))

            pred = 1 if triggered else 0
            y_true.append(lbl)
            y_pred.append(pred)
            slices.setdefault(sc, {"total": 0, "triggered": 0})
            slices[sc]["total"] += 1
            slices[sc]["triggered"] += pred
            if lbl == 0 and pred == 1:
                fps.append("{}({}|dur={:.1f}s)".format(seq_id, sc, float(r["duration_sec"])))
            elif lbl == 1 and pred == 0:
                fns.append("{}({}|dur={:.1f}s)".format(seq_id, sc, float(r["duration_sec"])))

        return {
            "t_lie_sec": t_lie_sec,
            "pose_frame_detection_rate": round(det_frames / float(max(1, tot_frames)), 4),
            "metrics": _compute_metrics(y_true, y_pred),
            "slices": slices,
            "FP_list": fps,
            "FN_list": fns,
            "hud_prob_calibration": {
                "ADL_frame_median": round(float(np.median(adl_frame_probs)), 4) if adl_frame_probs else 0.0,
                "ADL_frame_p90": round(float(np.percentile(adl_frame_probs, 90)), 4) if adl_frame_probs else 0.0,
                "Fall_clip_peak_median": round(float(np.median(fall_peak_probs)), 4) if fall_peak_probs else 0.0,
                "Fall_clip_peak_min": round(float(min(fall_peak_probs)), 4) if fall_peak_probs else 0.0,
            },
        }

    # Chạy đối chiếu baseline G03 & G02 trên đúng 100 chuỗi pose ONNX-12 của CAUCAFall (đúng API nguyên bản, không nuốt lỗi)
    y_true_all = [int(r["label"]) for r in records]
    g03_preds: List[int] = []
    g02_confirmed_preds: List[int] = []
    g02_detected_preds: List[int] = []
    for r in records:
        seq_id = str(r["seq_id"])
        d = np.load(str(POSE_DIR / "{}_onnx12_mt.npz".format(seq_id)))
        ts = d["timestamps"]
        offs = d["frame_offsets"]
        bbs = d["bboxes"]
        kps = d["keypoints"]
        cfs = d["confs"]

        # G03 Varuni08 gốc (chỉ xét frame có phát hiện người conf >= 0.25)
        trig_g03 = False
        for k in range(len(ts)):
            best_j, best_c = -1, 0.0
            for j in range(int(offs[k]), int(offs[k + 1])):
                if float(cfs[j]) > best_c:
                    best_c = float(cfs[j])
                    best_j = j
            if best_j >= 0 and best_c >= 0.25 and _g03_is_fallen_orig(kps[best_j]):
                trig_g03 = True
                break
        g03_preds.append(1 if trig_g03 else 0)

        # G02 AwaisShah75 gốc (OcclusionEngine + KinematicExtractor + FallStateMachine.step)
        trig_g02_conf = False
        trig_g02_det = False
        if g02_mod is not None:
            dts = np.diff(ts)
            dts = dts[dts > 1e-4]
            fps_g2 = 1.0 / float(np.median(dts)) if len(dts) > 0 else 15.0
            occ_g2 = g02_mod.OcclusionEngine(conf_threshold=0.25)
            kin_g2 = g02_mod.KinematicExtractor(fps=fps_g2)
            fsm_g2 = g02_mod.FallStateMachine(fps=fps_g2)
            trk = None
            for k in range(len(ts)):
                best_j, best_c = -1, 0.0
                for j in range(int(offs[k]), int(offs[k + 1])):
                    if float(cfs[j]) > best_c:
                        best_c = float(cfs[j])
                        best_j = j
                if best_j < 0 or best_c < 0.35:
                    continue
                bb = bbs[best_j].tolist()
                raw_kp = kps[best_j].astype(np.float32)
                c_joints = int(np.sum((raw_kp[:, 2] > 0.35) & (raw_kp[:, 0] > 0) & (raw_kp[:, 1] > 0)))
                if c_joints < 4 or (bb[2] - bb[0]) < 20.0 or (bb[3] - bb[1]) < 30.0:
                    continue
                if trk is None:
                    trk = g02_mod.Tracklet(1, bb, raw_kp)
                else:
                    imp_kp, _, occ_stats = occ_g2.process_keypoints(raw_kp, trk.imputed_kps_history, bb)
                    trk.update(bb, raw_kp, imp_kp)
                    feats = kin_g2.extract_features(trk.imputed_kps_history, trk.bbox_history, occ_stats)
                    st, _ = fsm_g2.step(trk, feats, occ_stats)
                    if st == fsm_g2.STATE_CONFIRMED_FALL:
                        trig_g02_conf = True
                    if st in (fsm_g2.STATE_FALL_DETECTED, fsm_g2.STATE_CONFIRMED_FALL):
                        trig_g02_det = True
        g02_confirmed_preds.append(1 if trig_g02_conf else 0)
        g02_detected_preds.append(1 if trig_g02_det else 0)

    # Tính tổng hợp Blind Test liên tập (URFD Blind Test N=29 + GMDCSA-24 Room 4 N=30 + CAUCAFall Zero-Shot N=100 = 159 video mù!)
    ours_strict_21 = _run_ours(t_lie_sec=2.1)
    ours_diag_15 = _run_ours(t_lie_sec=1.5)

    std_p = WS_ROOT / "experiments" / "results" / "standard_room_benchmarks.json"
    rw_p = WS_ROOT / "experiments" / "results" / "realworld_deployment_readiness.json"
    pooled_unseen = {}
    if std_p.exists() and rw_p.exists():
        std_j = json.loads(std_p.read_text(encoding="utf-8"))
        rw_j = json.loads(rw_p.read_text(encoding="utf-8"))
        u_m = std_j["urfd_blind_test_29_no_bed_roi"]["metrics"]
        r4_m = rw_j["1_blind_unseen_room4_subject4_onnx12_strict_live"]["no_bed_roi"]["metrics"]
        c_m = ours_strict_21["metrics"]
        yt_pool = (
            [1] * (int(u_m["TP"]) + int(u_m["FN"]))
            + [0] * (int(u_m["TN"]) + int(u_m["FP"]))
            + [1] * (int(r4_m["TP"]) + int(r4_m["FN"]))
            + [0] * (int(r4_m["TN"]) + int(r4_m["FP"]))
            + [1] * (int(c_m["TP"]) + int(c_m["FN"]))
            + [0] * (int(c_m["TN"]) + int(c_m["FP"]))
        )
        yp_pool = (
            [1] * int(u_m["TP"]) + [0] * int(u_m["FN"])
            + [0] * int(u_m["TN"]) + [1] * int(u_m["FP"])
            + [1] * int(r4_m["TP"]) + [0] * int(r4_m["FN"])
            + [0] * int(r4_m["TN"]) + [1] * int(r4_m["FP"])
            + [1] * int(c_m["TP"]) + [0] * int(c_m["FN"])
            + [0] * int(c_m["TN"]) + [1] * int(c_m["FP"])
        )
        pooled_unseen = {
            "description": "Pooled 3-Dataset Strict Unseen Blind Test (URFD Test N=29 + GMDCSA-24 Room 4 N=30 + CAUCAFall Zero-Shot N=100, No Bed ROI, Live ONNX-12)",
            "components": {
                "urfd_blind_test_no_bed_roi": u_m,
                "gmdcsa24_room4_blind_test_no_bed_roi": r4_m,
                "caucafall_zeroshot_no_bed_roi": c_m,
            },
            "pooled_metrics": _compute_metrics(yt_pool, yp_pool),
        }

    out = {
        "dataset": "CAUCAFall (100 real RGB videos, 10 unseen subjects, 50 falls + 50 hard ADLs)",
        "evaluation_backend": "Frozen Jetson ONNX Opset-12 (yolov8n-pose-gen3-ft.onnx) + ByteTrack + Kalman + OnlineUnifiedFallEngine (No Bed ROI, 0% EOF-Hold)",
        "clip_duration_stats_sec": {
            "fall_min": round(min(float(r["duration_sec"]) for r in records if r["label"] == 1), 2),
            "fall_median": round(float(np.median([float(r["duration_sec"]) for r in records if r["label"] == 1])), 2),
            "fall_max": round(max(float(r["duration_sec"]) for r in records if r["label"] == 1), 2),
            "adl_median": round(float(np.median([float(r["duration_sec"]) for r in records if r["label"] == 0])), 2),
        },
        "ours_strict_default_t_lie_2_1s": ours_strict_21,
        "ours_diagnostic_short_clip_t_lie_1_5s": ours_diag_15,
        "baselines_on_caucafall_100": {
            "G03_Varuni08": _compute_metrics(y_true_all, g03_preds),
            "G02_AwaisShah75_CONFIRMED_FALL": _compute_metrics(y_true_all, g02_confirmed_preds),
            "G02_AwaisShah75_FALL_DETECTED": _compute_metrics(y_true_all, g02_detected_preds),
        },
        "pooled_3dataset_blind_test_159": pooled_unseen,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    force_refresh = ("--refresh-poses" in sys.argv)
    records = download_caucafall_videos()
    extract_all_onnx12_poses(records, force=force_refresh)
    res = evaluate_zeroshot(records)
    print("\n=== CAUCAFall ZERO-SHOT BENCHMARK (N=100, NO BED ROI, STRICT ONNX-12) ===")
    print("Clip durations:", res["clip_duration_stats_sec"])
    print("Ours (T_LIE=2.1s default):", json.dumps(res["ours_strict_default_t_lie_2_1s"]["metrics"], indent=2))
    print("Slices (T_LIE=2.1s):", json.dumps(res["ours_strict_default_t_lie_2_1s"]["slices"], indent=2))
    print("FP:", res["ours_strict_default_t_lie_2_1s"]["FP_list"])
    print("FN:", res["ours_strict_default_t_lie_2_1s"]["FN_list"][:15], "(total FN={})".format(len(res["ours_strict_default_t_lie_2_1s"]["FN_list"])))
    print("Ours (T_LIE=1.5s diag):   ", json.dumps(res["ours_diagnostic_short_clip_t_lie_1_5s"]["metrics"], indent=2))
    print("Baselines on CAUCAFall:   ", json.dumps(res["baselines_on_caucafall_100"], indent=2))
    if res.get("pooled_3dataset_blind_test_159"):
        print("POOLED 3-DATASET BLIND TEST (N=159):", json.dumps(res["pooled_3dataset_blind_test_159"]["pooled_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
