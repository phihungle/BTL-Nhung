#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tune nhẹ mô hình YOLOv8n-pose trên tập Train/Val URFD kết hợp tăng cường ảnh tối IR
và mờ chuyển động (khóa đầu hồi quy khớp Pose Head để không quên tư thế giơ tay trên COCO),
xuất ra models/weights/yolov8n-pose-gen3-ft.pt.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import yaml

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from experiments.diagnose_realworld_stress import deg_motion_blur, deg_night_ir_lowlight


def _format_yolo_pose_line(box_xyxy: np.ndarray, kps_xyc: np.ndarray, w_img: int, h_img: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx = np.clip(0.5 * (x1 + x2) / w_img, 0.0, 1.0)
    cy = np.clip(0.5 * (y1 + y2) / h_img, 0.0, 1.0)
    bw = np.clip((x2 - x1) / w_img, 0.01, 1.0)
    bh = np.clip((y2 - y1) / h_img, 0.01, 1.0)
    parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
    for i in range(17):
        kx = np.clip(float(kps_xyc[i, 0]) / w_img, 0.0, 1.0)
        ky = np.clip(float(kps_xyc[i, 1]) / h_img, 0.0, 1.0)
        kc = float(kps_xyc[i, 2])
        vis = 2 if kc >= 0.35 else (1 if kc >= 0.15 else 0)
        if vis == 0:
            kx, ky = 0.0, 0.0
        parts.append(f"{kx:.6f} {ky:.6f} {vis}")
    return " ".join(parts)


def finetune_pose_backbone_for_ir_and_blur(force: bool = False) -> Path:
    ft_weights = WS_ROOT / "models" / "weights" / "yolov8n-pose-gen3-ft.pt"
    if ft_weights.exists() and ft_weights.stat().st_size > 2_000_000 and not force:
        return ft_weights

    base_weights = WS_ROOT / "models" / "weights" / "yolov8n-pose.pt"
    with open(WS_ROOT / "data" / "splits" / "urfd_real_splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    ds_root = WS_ROOT / "data" / "pose_sequences" / "domain_ft_dataset"
    if ds_root.exists():
        shutil.rmtree(ds_root)

    teacher = YOLO(str(base_weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)

    for split_key in ("train", "val"):
        img_dir = ds_root / "images" / split_key
        lbl_dir = ds_root / "labels" / split_key
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for it in splits[split_key]:
            sid = it["seq_id"]
            cap = cv2.VideoCapture(str(WS_ROOT / "data" / it["video_rel"]))
            n_tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            # Lấy mẫu đều ~12 khung hình trên mỗi video Train/Val
            step = max(4, n_tot // 12)
            sampled_frames = []
            sampled_ids = []
            idx = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if idx % step == 0:
                    sampled_frames.append(fr)
                    sampled_ids.append(idx)
                idx += 1
            cap.release()
            if not sampled_frames:
                continue

            res_list = teacher.predict(sampled_frames, batch=32, conf=0.45, verbose=False, device=device)
            for f_idx, fr_clean, r0 in zip(sampled_ids, sampled_frames, res_list):
                if r0.boxes is None or r0.keypoints is None or len(r0.boxes) == 0:
                    continue
                h_i, w_i = fr_clean.shape[:2]
                boxes = r0.boxes.xyxy.cpu().numpy()
                kps = r0.keypoints.data.cpu().numpy()
                lines = [_format_yolo_pose_line(boxes[j], kps[j], w_i, h_i) for j in range(len(boxes)) if kps[j].shape == (17, 3)]
                if not lines:
                    continue
                lbl_txt = "\n".join(lines) + "\n"

                # Lưu 3 biến thể miền cùng chung nhãn khung xương sạch: Clean + Night-IR + Motion-Blur
                variants = [
                    ("clean", fr_clean),
                    ("ir", deg_night_ir_lowlight(fr_clean, f_idx, rng)),
                    ("blur", deg_motion_blur(fr_clean, f_idx, rng)),
                ]
                for tag, img_var in variants:
                    stem = f"{sid}_{f_idx:04d}_{tag}"
                    cv2.imwrite(str(img_dir / f"{stem}.jpg"), img_var, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    (lbl_dir / f"{stem}.txt").write_text(lbl_txt, encoding="utf-8")

    yaml_path = ds_root / "domain_pose.yaml"
    yaml_cfg = {
        "path": str(ds_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [17, 3],
        "flip_idx": [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
        "names": {0: "person"},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    student = YOLO(str(base_weights))

    def _freeze_pose_kpt_head(trainer) -> None:
        # Khóa nhánh dự đoán tọa độ khớp cv4 ở tầng Pose cuối để giữ nguyên khả năng bắt tư thế tay giơ cao của COCO
        mdl = getattr(trainer, "model", None)
        if mdl is None:
            return
        for name, param in mdl.named_parameters():
            if ".22.cv4." in name or name.startswith("model.22.cv4."):
                param.requires_grad = False

    student.add_callback("on_train_start", _freeze_pose_kpt_head)
    run_dir = WS_ROOT / "models" / "checkpoints" / "pose_ft_runs"
    student.train(
        data=str(yaml_path),
        epochs=2,
        imgsz=640,
        batch=16,
        freeze=10,
        lr0=0.0002,
        lrf=0.2,
        mosaic=0.0,
        device=device,
        project=str(run_dir),
        name="gen3_ir_blur_ft",
        exist_ok=True,
        verbose=False,
    )

    best_pt = run_dir / "gen3_ir_blur_ft" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "gen3_ir_blur_ft" / "weights" / "last.pt"
    shutil.copy2(str(best_pt), str(ft_weights))

    # Dọn thư mục ảnh tạm và runs sau khi đã trích xuất trọng số tinh chỉnh gọn nhẹ (6.5 MB)
    shutil.rmtree(ds_root, ignore_errors=True)
    shutil.rmtree(run_dir, ignore_errors=True)
    print("Domain-adapted YOLOv8n-pose saved to:", ft_weights, "| size MB:", round(ft_weights.stat().st_size / 1e6, 2))
    return ft_weights


if __name__ == "__main__":
    finetune_pose_backbone_for_ir_and_blur()
