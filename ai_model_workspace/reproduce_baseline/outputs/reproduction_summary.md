# Kết Quả Chạy Đối Chiếu Các Repo GitHub Baseline (`G01, G02, G03`)

## 1. Các repo đã clone và chạy thử (`reproduce_baseline/repos/`)
- **`G02_AwaisShah75`** (`commit e91b31b`): `FALL_DETECTION_SYSTEM_DESIGN.md, README.md, SECURITY.md, core, fall_detection_all_in_one.py, main.py, requirements.txt, run.bat, run.py, test_generator.py, yolov8n-pose.pt`
- **`G03_Varuni08`** (`commit 4a7f64b`): `README.md, benchmark_results.txt, export_benchmark.py, fall_detector.py, requirements.txt`

## 2. Kết quả chạy thử `G01` (`ultralytics/ultralytics` — `yolov8n-pose.pt` + `ByteTrack`)
- **Ảnh kiểm chứng 17 khớp + Track ID:** `reproduce_baseline/outputs/g01_reproduced_17kp_bytetrack.jpg` (phát hiện `4` người, tensor `[4, 17, 3]`, `Track IDs = [1, 2, 3, 4]`).
- **Đo tốc độ (80 frame @ 640×480):** CPU laptop đạt **`22.43 FPS`** so với GPU `NVIDIA GeForce RTX 4050 Laptop GPU` đạt **`91.14 FPS`** (nhanh gấp `4.1×`). Trong `benchmark_results.txt` của `Varuni08`, chạy CPU chỉ đạt `7.6 FPS` PyTorch / `2.3 FPS` ONNX (`< 15 FPS`), cho thấy trên Jetson Nano cần dùng GPU qua TensorRT.

## 3. So sánh `G02 (AwaisShah75 FallStateMachine)` và `G03 (Varuni08 is_fallen)` trên `Val Split`

| Kịch bản (`Val Split`) | Nhãn chuẩn (`GT`) | `G03 Varuni08` (hàm `is_fallen` gốc) | `G02 AwaisShah75` (lớp `FallStateMachine` gốc) | Nhận xét rút ra |
| :--- | :---: | :---: | :---: | :--- |
| `true_fall_stay_down` | `1` | `10/10` | `10/10` | Cả 2 repo gốc đều bắt được ca ngã thật. |
| `fall_quick_recovery` | `0` | `10/10` | `1/10` | `G02` đặt `inactivity_sec = 1.5s` (ngắn hơn yêu cầu SPEC) nên dễ báo sớm khi người tự đứng dậy ngay. |
| `adl_bending_pickup` | `0` | `10/10` | `1/10` | `G03` báo giả nặng do dùng ngưỡng cố định `|shoulder_y - hip_y| < 40 px`; `G02` giảm báo giả nhờ xét thêm vận tốc rơi. |
| `adl_slow_lie_sleep` | `0` | `10/10` | `8/10` | `G03` báo giả 100%; `G02` vẫn dính báo giả một phần do nhiễu tốc độ góc `angular_vel > 35°/s` khi ngả lưng. |
| `adl_bed_zone_sleep` | `0` | `10/10` | `10/10` | Cả `G02` và `G03` đều chưa có `Bed Exclusion ROI` nên báo giả khi nằm xuống giường ngủ. |
| `adl_walking_sitting` | `0` | `0/10` | `0/10` | `G03` báo giả khi đứng xa camera (`~9 m`) vì ngưỡng `40 px` không chuẩn hóa theo tỉ lệ người. |

## 4. Các điểm cải tiến đưa vào `src/fall_fsm.py`
1. **Bỏ ngưỡng pixel cứng (`< 40 px` của `G03`):** Chuẩn hóa đặc trưng theo chiều cao/đường chéo hộp bao ($H_{\text{bbox}}, D_{\text{diag}}$) để ổn định khi thay đổi khoảng cách.
2. **Thêm đa giác loại trừ giường ngủ (`Bed Exclusion ROI`):** Giảm báo giả khi nằm xuống giường/sofa.
3. **Khóa thời gian đếm bất động `T_LIE` và quy tắc `PERSON_UP` đa người:** Tránh báo sớm khi người trượt ngã rồi tự đứng dậy ngay và không tắt nhầm cảnh báo khi có người khác đứng gần.
