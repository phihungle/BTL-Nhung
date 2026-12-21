#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tải tập con đa phòng từ kho dữ liệu công khai Le2i / ImViA (Charfi et al., 2013) qua HTTP Range
(Home_01, Home_02, Coffee_room_01, Coffee_room_02, Office, Lecture_room), chuẩn hóa về 640x360 @ 15 FPS
và trích xuất chuỗi khớp ONNX Opset-12 phục vụ riêng cho tập huấn luyện mạng 1D-TCN (0% đụng vào tập Test).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import zipfile
import zlib

import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from scripts.evaluate_caucafall_zeroshot import HTTPRangeFile
from src.config_loader import load_fall_ai_config
from src.pose_tracker import PoseTrackerEngine
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor

LE2I_URL = "https://www.kaggle.com/api/v1/datasets/download/tuyenldvn/falldataset-imvia"
RAW_OUT_DIR = WS_ROOT / "data" / "raw_videos" / "le2i_train_16_9"
POSE_OUT_DIR = WS_ROOT / "data" / "pose_sequences" / "le2i_onnx12_multitrack"
MANIFEST_PATH = WS_ROOT / "data" / "splits" / "le2i_train_splits.json"


class RetryHTTPRangeFile(HTTPRangeFile):
    """HTTPRangeFile bọc cơ chế retry (3 lần thử lại kèm exponential backoff) chống timeout HTTP Range."""

    def __init__(
        self,
        url: str,
        max_retries: int = 3,
        base_backoff_sec: float = 1.5,
        resolved_url: Optional[str] = None,
        known_size: Optional[int] = None,
    ) -> None:
        self._origin_url = url
        self._max_retries = max_retries
        self._base_backoff_sec = base_backoff_sec
        if resolved_url and known_size and known_size > 0:
            self.url = resolved_url
            self.size = int(known_size)
            self.pos = 0
        else:
            self._resolve_with_retry()

    def _resolve_with_retry(self) -> None:
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries + 1):
            try:
                super().__init__(self._origin_url)
                return
            except Exception as exc:
                last_err = exc
                if attempt < self._max_retries:
                    time.sleep(self._base_backoff_sec * (2 ** attempt))
        raise RuntimeError("Khong the khoi tao ket noi HTTP Range toi {} sau {} lan retry: {}".format(
            self._origin_url, self._max_retries, last_err
        ))

    def fetch_exact_range(self, start_pos: int, end_pos: int) -> bytes:
        expected_len = end_pos - start_pos + 1
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries + 1):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": "bytes={}-{}".format(start_pos, end_pos)},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != expected_len:
                    raise IOError("Incomplete HTTP Range read: got {} / {} bytes".format(len(data), expected_len))
                return data
            except Exception as exc:
                last_err = exc
                if attempt < self._max_retries:
                    time.sleep(self._base_backoff_sec * (2 ** attempt))
                    if attempt >= 1:
                        try:
                            saved_pos = self.pos
                            super().__init__(self._origin_url)
                            self.pos = saved_pos
                        except Exception:
                            pass
        raise RuntimeError("HTTP Range read bytes={}-{} that bai sau {} lan retry: {}".format(
            start_pos, end_pos, self._max_retries, last_err
        ))

    def read(self, n: Optional[int] = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        rem = min(int(n), self.size - self.pos)
        if rem <= 0:
            return b""
        start_pos = self.pos
        end_pos = min(self.size - 1, start_pos + rem - 1)
        data = self.fetch_exact_range(start_pos, end_pos)
        self.pos = start_pos + len(data)
        return data


def _download_zip_entry_bytes(
    origin_url: str,
    resolved_url: Optional[str],
    known_size: Optional[int],
    zinfo: zipfile.ZipInfo,
    max_retries: int = 3,
    base_backoff_sec: float = 1.5,
) -> bytes:
    """
    Tải toàn bộ 1 entry trong tệp ZIP/ZIP64 qua đúng 1 yêu cầu HTTP Range duy nhất (kèm 3 retries + backoff)
    và đối chiếu kích thước giải nén + mã kiểm tra CRC-32 phần cứng.
    """
    last_err: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            rf = RetryHTTPRangeFile(
                origin_url,
                max_retries=max_retries,
                base_backoff_sec=base_backoff_sec,
                resolved_url=resolved_url if attempt == 0 else None,
                known_size=known_size if attempt == 0 else None,
            )
            start_pos = int(zinfo.header_offset)
            csize = int(zinfo.compress_size)
            pad = 1024
            end_pos = min(rf.size - 1, start_pos + csize + pad - 1)
            raw = rf.fetch_exact_range(start_pos, end_pos)
            if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
                raise IOError("Local ZIP header khong hop le tai offset {}".format(start_pos))
            fnlen, exlen = struct.unpack_from("<HH", raw, 26)
            data_offset = 30 + int(fnlen) + int(exlen)
            needed = data_offset + csize
            if len(raw) < needed:
                tail = rf.fetch_exact_range(start_pos + len(raw), min(rf.size - 1, start_pos + needed - 1))
                raw = raw + tail
            comp_bytes = raw[data_offset : data_offset + csize]
            if len(comp_bytes) != csize:
                raise IOError("Thieu du lieu nen: {} / {}".format(len(comp_bytes), csize))

            if zinfo.compress_type == zipfile.ZIP_STORED:
                payload = comp_bytes
            elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(comp_bytes, -15)
            else:
                zf_fb = zipfile.ZipFile(rf)
                payload = zf_fb.read(zinfo.filename)

            if len(payload) != int(zinfo.file_size):
                raise IOError("Sai kich thuoc giai nen {}: {} != {}".format(
                    zinfo.filename, len(payload), zinfo.file_size
                ))
            crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
            crc_expect = int(zinfo.CRC) & 0xFFFFFFFF
            if crc_actual != crc_expect:
                raise IOError("Sai CRC-32 cho {}: {:08x} != {:08x}".format(
                    zinfo.filename, crc_actual, crc_expect
                ))
            return payload
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(base_backoff_sec * (2 ** attempt))
    raise RuntimeError("Khong the tai ZIP entry {} sau {} lan retry: {}".format(
        zinfo.filename, max_retries, last_err
    ))


def _inspect_mp4(mp4_path: Path) -> Tuple[bool, int, int, int]:
    """Kiểm tra file .mp4 tồn tại, đọc được khung hình thực, đúng 640x360 và > 20 frames."""
    if not (mp4_path.exists() and mp4_path.stat().st_size > 5000):
        return (False, 0, 0, 0)
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        cap.release()
        return (False, 0, 0, 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, first_fr = cap.read()
    if not ok or first_fr is None:
        cap.release()
        return (False, w, h, 0)
    fh, fw = first_fr.shape[:2]
    if w <= 0 or h <= 0:
        w, h = fw, fh
    if n_f <= 20:
        cnt = 1
        while True:
            ok_more, fr_more = cap.read()
            if not ok_more or fr_more is None:
                break
            cnt += 1
        n_f = cnt
    cap.release()
    is_ok = (w == 640 and h == 360 and fw == 640 and fh == 360 and n_f > 20)
    return (is_ok, w, h, n_f)


def _inspect_pose_npz(npz_path: Path) -> Tuple[bool, int, int]:
    """Kiểm tra file _onnx12_mt.npz tồn tại, mở sạch bằng np.load và có len(bboxes) > 0."""
    if not (npz_path.exists() and npz_path.stat().st_size > 200):
        return (False, 0, 0)
    try:
        with np.load(str(npz_path), allow_pickle=False) as data:
            req_keys = ("timestamps", "frame_offsets", "track_ids", "bboxes", "keypoints", "confs")
            for k in req_keys:
                if k not in data.files:
                    return (False, 0, 0)
            bboxes = data["bboxes"]
            timestamps = data["timestamps"]
            keypoints = data["keypoints"]
            n_det = int(len(bboxes))
            n_frames = int(len(timestamps))
            if n_det <= 0 or bboxes.ndim != 2 or bboxes.shape[1] != 4:
                return (False, n_frames, n_det)
            if keypoints.shape != (n_det, 17, 3) or n_frames <= 20:
                return (False, n_frames, n_det)
            return (True, n_frames, n_det)
    except Exception:
        return (False, 0, 0)


def _parse_le2i_annotation(txt: str, fps: float = 25.0) -> Tuple[int, float, float]:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) >= 2:
        try:
            f_start = int(float(lines[0].split(",")[0]))
            f_end = int(float(lines[1].split(",")[0]))
            if f_start > 0 and f_end >= f_start:
                return (1, round(f_start / max(fps, 1.0), 2), round(f_end / max(fps, 1.0), 2))
            if f_start == 0 and f_end == 0:
                return (0, 0.0, 0.0)
        except Exception:
            pass
    return (-1, 0.0, 0.0)


def select_and_download_le2i(max_falls: int = 20, max_adls: int = 12) -> List[Dict]:
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        try:
            saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            vids = saved.get("train", [])
            if len(vids) >= (max_falls + max_adls) and all(
                _inspect_mp4(WS_ROOT / "data" / x["video_rel"])[0] for x in vids
            ):
                print("[Le2i] Da co san {} video train hop le (640x360, >20 frames) tai {}".format(
                    len(vids), RAW_OUT_DIR
                ))
                return vids
        except Exception as exc:
            print("[Le2i] Manifest cu khong hop le ({}), tien hanh tai/kiem tra lai...".format(exc))

    rf = RetryHTTPRangeFile(LE2I_URL, max_retries=3, base_backoff_sec=1.5)
    resolved_url = rf.url
    known_size = rf.size
    zf = zipfile.ZipFile(rf)

    ann_entries = {}
    vid_entries = {}
    for inf in zf.infolist():
        if inf.is_dir():
            continue
        top = inf.filename.split("/")[0]
        stem = Path(inf.filename).stem
        if inf.filename.lower().endswith(".txt") and top != "README.txt":
            ann_entries[(top, stem)] = inf
        elif inf.filename.lower().endswith(".avi"):
            vid_entries[(top, stem)] = inf

    fall_cands = []
    adl_cands = []
    # Ưu tiên lọc các clip kích thước gọn (< 42 MB nén) trải đều qua cả 6 phòng
    sorted_keys = [k for k in sorted(vid_entries.keys(), key=lambda k: vid_entries[k].compress_size)
                   if vid_entries[k].compress_size <= 44_000_000]
    ann_keys_to_read = [k for k in sorted_keys if k in ann_entries]
    ann_texts: Dict[Tuple[str, str], str] = {}
    if ann_keys_to_read:
        def _fetch_ann(k: Tuple[str, str]) -> Tuple[Tuple[str, str], str]:
            raw_b = _download_zip_entry_bytes(
                LE2I_URL, resolved_url, known_size, ann_entries[k], max_retries=3, base_backoff_sec=1.5
            )
            return (k, raw_b.decode("utf-8", errors="ignore"))

        with ThreadPoolExecutor(max_workers=8) as ann_ex:
            for k_done, txt_done in ann_ex.map(_fetch_ann, ann_keys_to_read):
                ann_texts[k_done] = txt_done

    for key in sorted_keys:
        v_inf = vid_entries[key]
        room, stem = key
        if key in ann_texts:
            lbl, t1, t2 = _parse_le2i_annotation(ann_texts[key], fps=25.0)
            if lbl == 1:
                fall_cands.append((room, stem, v_inf, 1, t1, t2))
            elif lbl == 0:
                adl_cands.append((room, stem, v_inf, 0, 0.0, 0.0))
        elif room in ("Office", "Lecture_room"):
            # Hai phòng Office & Lecture_room trong Le2i gốc là tập kiểm tra ADL không có ngã
            adl_cands.append((room, stem, v_inf, 0, 0.0, 0.0))

    # Lấy mẫu cân bằng theo phòng (round-robin)
    def _pick_round_robin(cands: List[Tuple], limit: int) -> List[Tuple]:
        by_r: Dict[str, List[Tuple]] = {}
        for c in cands:
            by_r.setdefault(c[0], []).append(c)
        picked = []
        rooms = sorted(by_r.keys())
        idx_r = 0
        while len(picked) < limit and any(by_r.values()):
            r = rooms[idx_r % len(rooms)]
            idx_r += 1
            if by_r[r]:
                picked.append(by_r[r].pop(0))
        return picked

    sel_falls = _pick_round_robin(fall_cands, max_falls)
    sel_adls = _pick_round_robin(adl_cands, max_adls)
    selected = sel_falls + sel_adls
    print("[Le2i] Chon {} clip ({} Fall + {} ADL) tu {} phong...".format(
        len(selected), len(sel_falls), len(sel_adls), len(set(x[0] for x in selected))
    ))

    def _download_and_transcode(entry_tup: Tuple) -> Dict:
        room, stem, v_inf, lbl, t1, t2 = entry_tup
        num_part = "".join(ch for ch in stem if ch.isdigit()) or stem.replace(" ", "_")
        seq_id = "le2i_{}_{}_{}".format(room.lower(), "fall" if lbl == 1 else "adl", num_part)
        rel_mp4 = "raw_videos/le2i_train_16_9/{}.mp4".format(seq_id)
        dst_mp4 = WS_ROOT / "data" / rel_mp4

        ok_cached, _, _, n_f_cached = _inspect_mp4(dst_mp4)
        if not ok_cached:
            if dst_mp4.exists():
                try:
                    dst_mp4.unlink()
                except OSError:
                    pass

            max_dl_retries = 3
            last_err: Optional[BaseException] = None
            for attempt in range(max_dl_retries + 1):
                tmp_dir = Path(tempfile.mkdtemp(prefix="le2i_dl_"))
                try:
                    # Tải trọn vẹn entry AVI qua 1 HTTP Range request (có 3 retries + backoff + kiểm tra CRC-32)
                    use_cached_url = resolved_url if attempt == 0 else None
                    use_cached_sz = known_size if attempt == 0 else None
                    avi_bytes = _download_zip_entry_bytes(
                        LE2I_URL,
                        use_cached_url,
                        use_cached_sz,
                        v_inf,
                        max_retries=3,
                        base_backoff_sec=1.5,
                    )
                    tmp_avi = tmp_dir / "raw.avi"
                    tmp_mp4 = tmp_dir / "{}.mp4".format(seq_id)
                    tmp_avi.write_bytes(avi_bytes)
                    del avi_bytes

                    cap = cv2.VideoCapture(str(tmp_avi))
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                    if src_fps < 5.0 or src_fps > 120.0:
                        src_fps = 25.0
                    out_fps = 15.0
                    vw = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (640, 360))
                    next_out_t = 0.0
                    f_i = 0
                    while True:
                        ok, fr = cap.read()
                        if not ok or fr is None:
                            break
                        t_cur = f_i / src_fps
                        if t_cur + 1e-6 >= next_out_t:
                            # Pad 4:3 (320x240) sang 16:9 (640x360) giữ nguyên tỷ lệ cơ thể không méo khớp!
                            h_s, w_s = fr.shape[:2]
                            sc = min(640.0 / max(w_s, 1), 360.0 / max(h_s, 1))
                            nw, nh = int(round(w_s * sc)), int(round(h_s * sc))
                            rs = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                            pl = (640 - nw) // 2
                            pt = (360 - nh) // 2
                            canvas = cv2.copyMakeBorder(
                                rs, pt, 360 - nh - pt, pl, 640 - nw - pl,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114),
                            )
                            vw.write(canvas)
                            next_out_t += (1.0 / out_fps)
                        f_i += 1
                    cap.release()
                    vw.release()

                    ok_new, w_new, h_new, n_f_new = _inspect_mp4(tmp_mp4)
                    if not ok_new:
                        raise RuntimeError(
                            "Transcoded MP4 khong dat chuan 640x360 >20 frames ({}x{}, {} frames)".format(
                                w_new, h_new, n_f_new
                            )
                        )
                    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(tmp_mp4), str(dst_mp4))
                    n_f_cached = n_f_new
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < max_dl_retries:
                        wait_s = 2.0 * (2 ** attempt)
                        print("  [Le2i][Retry {}/{}] {} gap loi ({}), cho {:.1f}s...".format(
                            attempt + 1, max_dl_retries, seq_id, exc, wait_s
                        ))
                        time.sleep(wait_s)
                finally:
                    shutil.rmtree(str(tmp_dir), ignore_errors=True)

            if last_err is not None:
                raise RuntimeError("Tai & chuan hoa {} that bai sau {} lan retry: {}".format(
                    seq_id, max_dl_retries, last_err
                ))

        ok_final, w_fin, h_fin, n_f = _inspect_mp4(dst_mp4)
        if not ok_final:
            raise RuntimeError("MP4 {} khong hop le sau khi luu ({}x{}, {} frames)".format(
                dst_mp4, w_fin, h_fin, n_f
            ))
        dur_s = round(n_f / 15.0, 2)
        return {
            "seq_id": seq_id,
            "room": room,
            "video_rel": rel_mp4,
            "label": int(lbl),
            "scenario": "le2i_{}_fall".format(room.lower()) if lbl == 1 else "le2i_{}_adl".format(room.lower()),
            "fall_start_sec": t1,
            "fall_end_sec": min(t2, dur_s) if t2 > 0 else 0.0,
            "duration_sec": dur_s,
        }

    records = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_download_and_transcode, tup) for tup in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if idx % 8 == 0 or idx == len(selected):
                print("  [Le2i] Da tai & chuan hoa {}/{} clip (640x360 @ 15 FPS)".format(idx, len(selected)))

    records.sort(key=lambda x: x["seq_id"])
    payload = {
        "dataset": "Le2i / ImViA Multi-Room Training Subset (Training ONLY - Zero Overlap with URFD/GMDCSA/CAUCAFall)",
        "counts": {
            "total": len(records),
            "fall": sum(1 for x in records if x["label"] == 1),
            "adl": sum(1 for x in records if x["label"] == 0),
            "rooms": sorted(list(set(x["room"] for x in records))),
        },
        "train": records,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[Le2i] Luu manifest:", MANIFEST_PATH, "| counts:", payload["counts"])
    return records


def _extract_worker(args_tup: Tuple[str, str, str, str]) -> str:
    sid, vid_p, out_p_str, onnx_p = args_tup
    out_p = Path(out_p_str)
    if _inspect_pose_npz(out_p)[0]:
        return sid
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass
    tracker = PoseTrackerEngine(onnx_p, det_conf_thresh=0.25, prefer_edge_runtime=True)
    enh = AdaptiveNightIREnhancer()
    kal = SkeletonKalmanPreprocessor()

    cap = cv2.VideoCapture(vid_p)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    ts_list = []
    frame_offsets = [0]
    tids_flat, bbs_flat, kps_flat, cfs_flat = [], [], [], []
    idx = 0
    while True:
        ok, raw_fr = cap.read()
        if not ok or raw_fr is None:
            break
        t_s = idx / max(fps, 1.0)
        ts_list.append(t_s)
        fr, ir_f, bl_f, _, _ = enh.process_periodic(raw_fr, 15)
        tracker.set_det_conf(enh.adaptive_det_conf(0.25, ir_f, bl_f))
        tr_raw = tracker.infer_frame(fr, t_s)
        for p in tr_raw:
            sm_kp = kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=t_s)
            tids_flat.append(int(p.track_id))
            bbs_flat.append(np.array(p.bbox_xyxy, dtype=np.float32))
            kps_flat.append(sm_kp.astype(np.float32))
            cfs_flat.append(float(p.det_conf))
        frame_offsets.append(len(tids_flat))
        idx += 1
    cap.release()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_p.with_name("{}.tmp.npz".format(out_p.stem))
    np.savez_compressed(
        str(tmp_npz),
        timestamps=np.array(ts_list, dtype=np.float32),
        frame_offsets=np.array(frame_offsets, dtype=np.int32),
        track_ids=np.array(tids_flat, dtype=np.int32),
        bboxes=np.stack(bbs_flat, axis=0) if bbs_flat else np.zeros((0, 4), dtype=np.float32),
        keypoints=np.stack(kps_flat, axis=0) if kps_flat else np.zeros((0, 17, 3), dtype=np.float32),
        confs=np.array(cfs_flat, dtype=np.float32),
    )
    shutil.move(str(tmp_npz), str(out_p))
    return sid


def extract_le2i_poses(records: List[Dict], force: bool = False) -> None:
    POSE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_fall_ai_config()
    onnx_p = str(cfg.model.pose_onnx_weights)
    jobs = []
    for r in records:
        out_p = POSE_OUT_DIR / "{}_onnx12_mt.npz".format(r["seq_id"])
        if force and out_p.exists():
            out_p.unlink()
        if not _inspect_pose_npz(out_p)[0]:
            if out_p.exists():
                try:
                    out_p.unlink()
                except OSError:
                    pass
            jobs.append((r["seq_id"], str(WS_ROOT / "data" / r["video_rel"]), str(out_p), onnx_p))
    if not jobs:
        print("[Le2i] Da co du {} file pose ONNX-12 hop le.".format(len(records)))
        return
    print("[Le2i] Trich xuat pose ONNX-12 cho {} clip (4 workers)...".format(len(jobs)))
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_extract_worker, j) for j in jobs]
        done = 0
        for f in as_completed(futs):
            _ = f.result()
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print("  [Le2i] Extracted ONNX-12 poses: {}/{}".format(done, len(jobs)))


def verify_le2i_dataset(records: List[Dict], check_poses: bool = True) -> Dict[str, Any]:
    """
    Kiểm định toàn vẹn thư mục data/raw_videos/le2i_train_16_9/ (mọi .mp4 đạt 640x360 & > 20 frames)
    và data/pose_sequences/le2i_onnx12_multitrack/ (mọi _onnx12_mt.npz mở sạch bằng np.load & len(bboxes) > 0).
    """
    expected_mp4s = {WS_ROOT / "data" / r["video_rel"] for r in records}
    actual_mp4s = set(RAW_OUT_DIR.glob("*.mp4")) if RAW_OUT_DIR.exists() else set()
    all_mp4s = sorted(expected_mp4s | actual_mp4s)
    if len(expected_mp4s) != len(records) or not expected_mp4s.issubset(actual_mp4s):
        missing = sorted(str(p.name) for p in (expected_mp4s - actual_mp4s))
        raise RuntimeError("[Le2i][Verify] Thieu file MP4 trong {}: {}".format(RAW_OUT_DIR, missing))

    mp4_frames: List[int] = []
    bad_mp4s: List[str] = []
    for mp4_p in all_mp4s:
        ok, w, h, n_f = _inspect_mp4(mp4_p)
        if not ok:
            bad_mp4s.append("{} ({}x{}, {} frames)".format(mp4_p.name, w, h, n_f))
        else:
            mp4_frames.append(n_f)
    if bad_mp4s:
        raise RuntimeError("[Le2i][Verify] Phat hien MP4 khong dat chuan 640x360 >20 frames: {}".format(bad_mp4s))

    summary: Dict[str, Any] = {
        "mp4_verified": len(all_mp4s),
        "mp4_min_frames": min(mp4_frames) if mp4_frames else 0,
        "mp4_max_frames": max(mp4_frames) if mp4_frames else 0,
        "mp4_total_frames": sum(mp4_frames),
    }

    if check_poses:
        expected_npzs = {POSE_OUT_DIR / "{}_onnx12_mt.npz".format(r["seq_id"]) for r in records}
        actual_npzs = set(POSE_OUT_DIR.glob("*_onnx12_mt.npz")) if POSE_OUT_DIR.exists() else set()
        if not expected_npzs.issubset(actual_npzs):
            missing_npz = sorted(str(p.name) for p in (expected_npzs - actual_npzs))
            raise RuntimeError("[Le2i][Verify] Thieu pose cache ONNX-12 trong {}: {}".format(POSE_OUT_DIR, missing_npz))

        all_npzs = sorted(expected_npzs | actual_npzs)
        det_counts: List[int] = []
        bad_npzs: List[str] = []
        for npz_p in all_npzs:
            ok_npz, n_fr, n_det = _inspect_pose_npz(npz_p)
            if not ok_npz:
                bad_npzs.append("{} (frames={}, bboxes={})".format(npz_p.name, n_fr, n_det))
            else:
                det_counts.append(n_det)
        if bad_npzs:
            raise RuntimeError(
                "[Le2i][Verify] Phat hien _onnx12_mt.npz loi hoac rong (len(bboxes) <= 0): {}".format(bad_npzs)
            )
        summary.update({
            "npz_verified": len(all_npzs),
            "npz_min_bboxes": min(det_counts) if det_counts else 0,
            "npz_max_bboxes": max(det_counts) if det_counts else 0,
            "npz_total_bboxes": sum(det_counts),
        })

    print("[Le2i][Verify] PASS:", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--force-pose", action="store_true")
    args = ap.parse_args()

    recs = select_and_download_le2i(max_falls=20, max_adls=12)
    if not args.download_only:
        extract_le2i_poses(recs, force=args.force_pose)
    verify_le2i_dataset(recs, check_poses=not args.download_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
