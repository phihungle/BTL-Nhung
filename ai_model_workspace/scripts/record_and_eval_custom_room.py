#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script quay nhanh video thử nghiệm từ camera EZVIZ / webcam (--record: phím f=ngã, u=ngã rồi đứng dậy,
a=sinh hoạt, q=thoát) và chấm độ chính xác tự động trên thư mục clip (--eval-dir) bằng pipeline biên.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from src.config_loader import clone_cfg, load_fall_ai_config
from src.online_fall_engine import OnlineUnifiedFallEngine
from src.pose_tracker import PoseTrackerEngine, TrackedPerson
from src.preprocessing import AdaptiveNightIREnhancer, SkeletonKalmanPreprocessor
from src.spi_master_driver import JetsonSPIMaster
from src.video_ingest import FramePacer, LowLatencyVideoStream, build_ezviz_rtsp_url


def _infer_meta_from_filename(mp4_path: Path) -> Dict:
    stem = mp4_path.stem.lower()
    if stem.startswith("up_") or "recovery" in stem or "standup" in stem:
        return {"filename": mp4_path.name, "label": 1, "expect_person_up": True, "scenario": "fall_then_standup"}
    if stem.startswith("fall_") or stem.startswith("mp_fall") or "fall" in stem:
        return {"filename": mp4_path.name, "label": 1, "expect_person_up": False, "scenario": "real_fall"}
    return {"filename": mp4_path.name, "label": 0, "expect_person_up": False, "scenario": "real_adl"}


def record_custom_clips(source: str, out_dir: Path, clip_sec: float = 15.0) -> int:
    cfg = load_fall_ai_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else []

    stream = LowLatencyVideoStream(
        source,
        cfg.camera.frame_width,
        cfg.camera.frame_height,
        cfg.camera.ffmpeg_low_delay_opts,
        cfg.camera.preserve_aspect_ratio,
        prefer_jetson_nvdec=cfg.camera.prefer_jetson_gstreamer_nvdec,
        target_fps=15.0,
    )
    if not stream.start():
        raise RuntimeError("Không mở được nguồn camera/RTSP: {}".format(source))

    pacer = FramePacer(15.0)
    win = "EZVIZ Custom Recorder (f=Fall | u=Fall+Up | a=ADL | q=Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0))
    cv2.resizeWindow(win, 1280, 720)

    rec_writer = None  # type: Optional[cv2.VideoWriter]
    rec_frames_left = 0
    rec_meta = None  # type: Optional[Dict]

    try:
        while True:
            ok, frame, _ = stream.read_timed()
            if not ok or frame is None:
                pacer.wait()
                continue

            vis = frame.copy()
            h_f, w_f = vis.shape[:2]
            if rec_writer is not None and rec_frames_left > 0:
                rec_writer.write(frame)
                rec_frames_left -= 1
                cv2.circle(vis, (20, 20), 8, (0, 0, 255), -1)
                cv2.putText(
                    vis,
                    "REC {} ({:.1f}s left)".format(rec_meta["filename"] if rec_meta else "", rec_frames_left / 15.0),
                    (36, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
                if rec_frames_left <= 0:
                    rec_writer.release()
                    rec_writer = None
                    if rec_meta is not None:
                        manifest.append(rec_meta)
                        manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                        print("[SAVED] {} -> {}".format(rec_meta["filename"], manifest_p))
                        rec_meta = None
            else:
                cv2.rectangle(vis, (0, 0), (w_f, 30), (30, 45, 60), -1)
                cv2.putText(
                    vis,
                    "READY (clips={}) | [f]=Fall [u]=Fall+StandUp [a]=ADL [q]=Quit".format(len(manifest)),
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1,
                )

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if rec_writer is None and key in (ord("f"), ord("u"), ord("a")):
                ts_tag = time.strftime("%Y%m%d_%H%M%S")
                if key == ord("f"):
                    fname = "fall_{}.mp4".format(ts_tag)
                    dur_s = clip_sec
                    rec_meta = {"filename": fname, "label": 1, "expect_person_up": False, "scenario": "real_fall"}
                elif key == ord("u"):
                    fname = "up_{}.mp4".format(ts_tag)
                    dur_s = max(clip_sec, 18.0)
                    rec_meta = {"filename": fname, "label": 1, "expect_person_up": True, "scenario": "fall_then_standup"}
                else:
                    fname = "adl_{}.mp4".format(ts_tag)
                    dur_s = clip_sec
                    rec_meta = {"filename": fname, "label": 0, "expect_person_up": False, "scenario": "real_adl"}
                rec_writer = cv2.VideoWriter(str(out_dir / fname), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w_f, h_f))
                rec_frames_left = int(round(dur_s * 15.0))
                print("[REC START] {} ({:.0f}s)...".format(fname, dur_s))
            pacer.wait()
    finally:
        if rec_writer is not None:
            rec_writer.release()
        stream.stop()
        cv2.destroyAllWindows()
    return 0


def evaluate_custom_folder(eval_dir: Path, weights_override: Optional[str] = None, t_lie_override: Optional[float] = None) -> Dict:
    cfg = load_fall_ai_config()
    if t_lie_override is not None:
        cfg = clone_cfg(cfg, kinematics=clone_cfg(cfg.kinematics, t_lie_sec=float(t_lie_override)))

    manifest_p = eval_dir / "manifest.json"
    if manifest_p.exists():
        items = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        items = [_infer_meta_from_filename(p) for p in sorted(eval_dir.glob("*.mp4"))]

    if not items:
        raise FileNotFoundError("Không tìm thấy file .mp4 nào trong: {}".format(eval_dir))

    w_path = weights_override if weights_override else cfg.model.pose_onnx_weights
    tracker = PoseTrackerEngine(str(w_path), det_conf_thresh=cfg.model.det_conf_thresh, prefer_edge_runtime=True)
    enh = AdaptiveNightIREnhancer()

    tp, tn, fp, fn = 0, 0, 0, 0
    up_expected, up_passed = 0, 0
    per_clip = []  # type: List[Dict]

    for it in items:
        vid_p = eval_dir / it["filename"]
        if not vid_p.exists():
            continue
        lbl = int(it["label"])
        exp_up = bool(it.get("expect_person_up", False))

        tracker.reset()
        kal = SkeletonKalmanPreprocessor()
        eng = OnlineUnifiedFallEngine(cfg)
        spi = JetsonSPIMaster(use_hardware=False)

        stream = LowLatencyVideoStream(
            str(vid_p),
            cfg.camera.frame_width,
            cfg.camera.frame_height,
            cfg.camera.ffmpeg_low_delay_opts,
            cfg.camera.preserve_aspect_ratio,
            prefer_jetson_nvdec=False,
            target_fps=15.0,
        )
        if not stream.start():
            continue

        got_fall = False
        got_up_after_fall = False
        max_p = 0.0
        n_frames = 0
        try:
            while True:
                ok, fr, t_s = stream.read_timed()
                if not ok or fr is None:
                    break
                h_f, w_f = fr.shape[:2]
                _, ir_f, bl_f, _, _ = enh.process_periodic(fr, 15)
                tracker.set_det_conf(enh.adaptive_det_conf(cfg.model.det_conf_thresh, ir_f, bl_f))
                tr_raw = tracker.infer_frame(fr, t_s)
                tr = [
                    TrackedPerson(p.track_id, p.bbox_xyxy, kal.update(p.track_id, p.keypoints_xyc, timestamp_sec=t_s), p.det_conf, t_s)
                    for p in tr_raw
                ]
                dec, probs = eng.step_frame(tr, t_s, frame_size=(w_f, h_f))
                if probs:
                    max_p = max(max_p, max(probs.values()))
                spi.send_ai_decision(dec.cmd_byte, dec.arg_byte, has_active_fall=len(dec.active_fallen_ids) > 0)
                if dec.cmd_byte == cfg.spi.cmd_fall_confirmed:
                    got_fall = True
                elif got_fall and dec.cmd_byte == cfg.spi.cmd_person_up:
                    got_up_after_fall = True
                n_frames += 1
        finally:
            stream.stop()
            spi.close()

        if lbl == 1:
            if got_fall:
                tp += 1
            else:
                fn += 1
        else:
            if got_fall:
                fp += 1
            else:
                tn += 1

        if exp_up:
            up_expected += 1
            if got_fall and got_up_after_fall:
                up_passed += 1

        per_clip.append(
            {
                "filename": it["filename"],
                "label": lbl,
                "scenario": it.get("scenario", ""),
                "frames": n_frames,
                "pred_fall": got_fall,
                "pred_person_up_after_fall": got_up_after_fall,
                "hud_max_prob": round(max_p, 3),
                "correct": (int(got_fall) == lbl) and ((not exp_up) or got_up_after_fall),
            }
        )

    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f1 = (2.0 * pr * rc / max(pr + rc, 1e-9)) if (pr + rc) > 0 else 0.0
    far = fp / max(fp + tn, 1)
    report = {
        "eval_dir": str(eval_dir),
        "backend": tracker.backend_type,
        "t_lie_sec": cfg.kinematics.t_lie_sec,
        "summary": {
            "total_clips": len(per_clip),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Precision": round(pr, 4),
            "Recall": round(rc, 4),
            "F1": round(f1, 4),
            "FAR": round(far, 4),
            "person_up_recovery_passed": "{}/{}".format(up_passed, up_expected),
        },
        "clips": per_clip,
    }
    out_json = eval_dir / "custom_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Thu hình & Chấm điểm Tự động Tập Video Phòng Thực Tế (EZVIZ / Webcam)")
    ap.add_argument("--record", action="store_true", help="Mở cửa sổ thu clip gắn nhãn (f/u/a)")
    ap.add_argument("--eval-dir", default=None, help="Đường dẫn thư mục chứa clip .mp4 cần chấm tự động")
    ap.add_argument("--source", default="0", help="Nguồn video/webcam khi --record (mặc định 0)")
    ap.add_argument("--ezviz-ip", default=None, help="IP LAN của Camera EZVIZ C6N Pro 2K")
    ap.add_argument("--ezviz-code", default=None, help="Mã Verification Code 6 chữ in hoa dưới đáy cam")
    ap.add_argument("--out-dir", default=str(WS_ROOT / "data" / "raw_videos" / "custom_ezviz"), help="Thư mục lưu clip khi --record")
    ap.add_argument("--clip-sec", type=float, default=15.0, help="Thời lượng mỗi clip ghi (giây)")
    ap.add_argument("--weights", default=None, help="Trọng số tùy chọn (.engine / .onnx)")
    ap.add_argument("--t-lie", type=float, default=None, help="Ghi đè T_LIE khi chấm điểm")
    args = ap.parse_args()

    if args.record:
        src = build_ezviz_rtsp_url(args.ezviz_ip, args.ezviz_code, substream=True) if (args.ezviz_ip and args.ezviz_code) else args.source
        return record_custom_clips(src, Path(args.out_dir), clip_sec=args.clip_sec)
    if args.eval_dir:
        evaluate_custom_folder(Path(args.eval_dir), weights_override=args.weights, t_lie_override=args.t_lie)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
