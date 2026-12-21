# Khối AI Phát Hiện Té Ngã Trên Jetson Nano (`ai_model_workspace`)

Thư mục này chứa mã nguồn Python (`3.6.9+`), file cấu hình, manifest chia 3 tập dữ liệu `URFD`, `GMDCSA-24` & `CAUCAFall` (`319` video), biểu đồ kết quả thực nghiệm, báo cáo và bộ 44 bài kiểm thử cho phần AI trong đồ án môn Hệ Thống Nhúng. Các file dung lượng lớn (`.venv/`, video `.mp4`/`.avi`, chuỗi pose `.npz`, trọng số `.pt/.onnx/.engine`, `dist/*.tar.gz`) được bỏ qua trong `.gitignore`.

---

## 1. Cấu trúc thư mục

```text
ai_model_workspace/
├── configs/
│   └── fall_ai_config.yaml                        # Cấu hình camera EZVIZ C6N Pro (16:9), tham số FSM, Bed ROI mặc định [] và SPI1
├── dist/
│   └── fall_ai_jetson_nano_r32_7_5.tar.gz         # Gói nén deploy sang Jetson Nano (~11.1 MB, 18 file, Python 3.6.9, không cần PyTorch/pycuda)
├── scripts/
│   ├── jetson_setup_and_run.sh                    # Script bật MAXN 10W, build TensorRT FP16 bằng trtexec và chạy pipeline trên Jetson
│   ├── build_jetson_deploy_bundle.py              # Đóng gói runtime và kiểm tra cú pháp Python 3.6.9 -> dist/fall_ai_jetson_nano_r32_7_5.tar.gz
│   ├── verify_and_freeze_dataset.py               # Kiểm tra 219 video + 219 file pose ONNX-12 + SHA-256 chống rò rỉ Train/Val/Test
│   ├── build_spec_acceptance_suite.py             # Tạo bộ 10 clip 16:9 kiểm thử FR-01/FR-02/FR-03 (PERSON_UP + 2 người) từ Subject 4
│   ├── evaluate_caucafall_zeroshot.py             # Tải và chấm chéo Zero-Shot 100 video CAUCAFall (10 người mới, góc áp trần ~50°)
│   ├── prepare_le2i_training_data.py              # Tải 32 video đa phòng Le2i/ImViA (6 phòng) bổ sung riêng cho tập Train 1D-TCN
│   └── record_and_eval_custom_room.py             # Quay nhanh video thử nghiệm từ EZVIZ/Webcam và tự tính Precision/Recall/F1/FAR
├── data/
│   ├── README_DATA.md                             # Mô tả 319 video (70 URFD + 149 GMDCSA-24 + 100 CAUCAFall) và 10 clip test 04_SPEC
│   ├── raw_videos/
│   │   ├── urfd_rgb/                              # 70 video URFD Cam0 (30 ngã + 40 sinh hoạt)
│   │   ├── gmdcsa24_16_9/                         # 149 video 16:9 (640×360 @ 15 FPS) 4 phòng GMDCSA-24 (43 clip tắt đèn)
│   │   ├── caucafall/                             # 100 video CAUCAFall (50 ngã 5 hướng + 50 ADL khó, kiểm định Zero-Shot)
│   │   └── spec_acceptance_16_9/                  # 10 video 16:9 kiểm thử chức năng 04_SPEC (gồm 2 clip PERSON_UP + 2 clip 2 người)
│   ├── pose_sequences/                            # Chuỗi 17 khớp đa người trích xuất bằng ONNX Opset-12
│   └── splits/
│       ├── dataset_freeze_manifest.json           # Bảng kiểm kê SHA-256 cho toàn bộ 219 video URFD/GMDCSA-24 và 10 clip 04_SPEC
│       ├── urfd_real_splits.json                  # Chia cố định 70 video URFD: 27 Train / 14 Val / 29 Test
│       ├── gmdcsa24_full_splits.json              # Chia theo Subject/Phòng (S1+S2 Train: 78 | S3 Val: 40 | S4 Test: 31)
│       ├── gmdcsa24_external_test.json            # Tập đối chiếu 32 video GMDCSA-24 (>= 3s, 7 clip tắt đèn)
│       ├── le2i_train_splits.json                 # Tập 32 video đa phòng Le2i/ImViA (20 ngã + 12 ADL, chỉ dùng cho Train 1D-TCN)
│       └── caucafall_zeroshot_splits.json         # Danh sách 100 video CAUCAFall kiểm định chéo Zero-Shot (0 trùng SHA-256)
├── models/
│   ├── weights/
│   │   ├── yolov8n-pose-gen3-ft.pt                # Trọng số PyTorch YOLOv8n-pose fine-tune ảnh tối IR + blur (dùng trên PC)
│   │   └── yolov8n-pose-gen3-ft.onnx              # Trọng số ONNX IR=7, Opset=12 (384×640, 13.38 MB) cho TensorRT 8.2.1 trên Jetson Nano
│   └── checkpoints/
│       ├── causal_fall_tcn_gen5.npz               # Trọng số 1D-TCN đã gộp BatchNorm chạy thuần NumPy (37.6 KB, không cần PyTorch)
│       └── causal_fall_tcn_gen3.pt                # Checkpoint PyTorch gốc tương ứng (sai số tối đa 1.34e-7 so với bản NumPy)
├── reproduce_baseline/
│   ├── repos/                                     # Mã nguồn clone của G02 (AwaisShah75) và G03 (Varuni08)
│   ├── run_all_reproductions.py                   # Chạy baseline G01, G02, G03 và đo FPS CPU/GPU
│   ├── render_real_video_comparisons.py           # Xuất 4 video .mp4 so sánh 2×2 bằng OnlineUnifiedFallEngine
│   └── outputs/
│       ├── videos/quad_compare_*.mp4              # 4 video đối chứng (fall-02, adl-10, adl-35, gmd_s4_fall_03)
│       └── real_video_4way_comparison.png         # Ảnh tổng hợp so sánh 4 phương pháp (300 DPI)
├── src/
│   ├── config_loader.py                           # Đọc file YAML cấu hình (tương thích Python 3.6.9, không dùng dataclasses)
│   ├── video_ingest.py                            # Đọc RTSP EZVIZ (GStreamer NVDEC H.264/H.265), Webcam (--source 0) và MP4 (15 FPS)
│   ├── preprocessing.py                           # Kiểm tra độ sáng IR (15 frame/lần), lọc Kalman 17 khớp đa người và kiểm tra xoay PTZ
│   ├── pose_tracker.py                            # TensorRT 8.2 FP16 (ctypes libcudart.so.10.2, không cần pycuda) / ONNX Opset-12 + ByteTrack NumPy
│   ├── features_17kp.py                           # Trích xuất đặc trưng 17 khớp, vùng loại trừ giường Bed ROI và kiểm tra chống tay plank
│   ├── fall_fsm.py                                # Máy trạng thái FSM (đếm đủ 100% T_LIE, bàn giao Track ID, lọc chống đẩy/ngồi sau bàn)
│   ├── temporal_seq_net.py                        # Mạng 1D-TCN nhân quả (W=75 frame) chạy bằng NumPy (.npz) và làm mượt EMA
│   ├── online_fall_engine.py                      # Kết hợp FSM và 1D-TCN NumPy trong một engine chạy trực tuyến
│   ├── spi_packet.py                              # Đóng gói khung SPI 6-byte CRC-8 (0x07), đồng bộ trạng thái STM32 và cờ ACK 0x04
│   ├── spi_master_driver.py                       # Driver /dev/spidev0.0 (1 MHz), chốt ACK theo ca ngã và tự phục hồi khi STM32 reset IWDG
│   └── pipeline_runner.py                         # Chạy pipeline hoàn chỉnh, hiển thị HUD (--show) và chọn 4 góc Bed ROI (--pick-bed-roi)
├── experiments/
│   ├── expand_data_and_retrain_tcn.py             # Tải 149 clip GMDCSA-24, chia theo Subject và huấn luyện lại 1D-TCN
│   ├── evaluate_standard_room_benchmarks.py       # Chạy đánh giá URFD (29 Test / 70 Full) và GMDCSA-24 32 clip qua ONNX Opset-12
│   ├── evaluate_realworld_deployment_readiness.py # Kiểm tra 4 phòng GMDCSA-24, phân bố p_fall HUD, SPI/Wi-Fi stall, 2 người và AST Py3.6
│   ├── generate_final_charts.py                   # Vẽ biểu đồ kết quả 300 DPI từ các file JSON thực nghiệm
│   └── results/
│       ├── comprehensive_ai_evaluation_report.md  # Báo cáo kết quả thực nghiệm khối AI (khớp với 04_SPEC và các file JSON)
│       ├── final_ai_benchmark_overview.png        # Biểu đồ hiệu năng 4 phòng, 81 clip ADL và phân bố xác suất TCN
│       └── edge_latency_and_fps_benchmark.png     # Biểu đồ độ trễ suy luận trên quỹ 15 FPS và kích thước file deploy trên Jetson Nano
└── tests/
    └── test_ai_pipeline.py                        # Bộ 44 bài test tự động (44/44 PASS, gồm test dữ liệu, mất dấu >35s, ACK_SEQ và tarball Jetson)
```

---

## 2. Hướng dẫn chạy thử trên PC và triển khai sang Jetson Nano 4GB

### 2.1. Chạy kiểm thử trên Windows (`.venv`)
```powershell
# 1. Chạy bộ 44 bài kiểm thử tự động (AST Python 3.6.9, T_LIE, SPI ACK_SEQ/0x04, toàn vẹn dữ liệu, tarball Jetson)
.\.venv\Scripts\python.exe -B tests\test_ai_pipeline.py

# 2. Chạy thử trực tiếp với Webcam ('--source 0') hoặc camera EZVIZ RTSP
.\.venv\Scripts\python.exe -B src\pipeline_runner.py --source 0 --edge-runtime --show
.\.venv\Scripts\python.exe -B src\pipeline_runner.py --ezviz-ip 192.168.1.50 --ezviz-code ABCDEF --pick-bed-roi

# 3. Quay nhanh clip tại phòng thật (phím f/u/a/q) và tự chấm độ chính xác qua ONNX Opset-12
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --record --source 0 --out-dir data\raw_videos\custom_room --clip-sec 15
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --eval-dir data\raw_videos\custom_room

# 4. Đóng gói lại file triển khai cho Jetson Nano (~11.1 MB)
.\.venv\Scripts\python.exe -B scripts\build_jetson_deploy_bundle.py
```

### 2.2. Chép gói triển khai sang NVIDIA Jetson Nano 4GB (`192.168.55.1`)
```powershell
# Chép gói nén sạch sang Jetson (đã chuẩn hóa dòng LF, không cần PyTorch hay pycuda)
scp dist/fall_ai_jetson_nano_r32_7_5.tar.gz <user>@192.168.55.1:~/
```
```bash
# Trên Terminal Jetson Nano (L4T R32.7.5, Python 3.6.9, TensorRT 8.2.1):
tar -xzf ~/fall_ai_jetson_nano_r32_7_5.tar.gz -C ~
cd ~/fall_ai_edge
cat DEPLOY_QUICKSTART.txt

# 1. Chọn 4 góc mặt nệm giường tại phòng lắp camera (lưu vào configs/fall_ai_config.yaml):
bash scripts/jetson_setup_and_run.sh 192.168.1.50 ABCDEF --pick-bed-roi

# 2. Chạy pipeline hoàn chỉnh (bật MAXN 10W nếu dùng nguồn 5V-4A + jumper J48, tự build TensorRT FP16 và bật SPI1):
bash scripts/jetson_setup_and_run.sh 192.168.1.50 ABCDEF --show

# 3. Chạy dự phòng bằng Webcam USB nếu phòng bảo vệ không có mạng RTSP:
python3 -B src/pipeline_runner.py --source 0 --weights models/weights/yolov8n-pose-gen3-ft.engine --edge-runtime --hw-spi --show
```
