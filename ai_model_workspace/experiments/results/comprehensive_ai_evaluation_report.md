# Báo Cáo Thực Nghiệm Khối AI Phát Hiện Té Ngã (`Jetson Nano 4GB + EZVIZ C6N Pro 2K + STM32F103`)

Tài liệu này tổng hợp kiến trúc pipeline AI, dữ liệu thực nghiệm (`219` video chuẩn trích xuất đồng nhất bằng `ONNX Opset-12` và `10` clip kiểm thử theo đặc tả `04_SPEC`), kết quả đo trên các tập kiểm thử độc lập, kiểm tra giao tiếp `SPI1` với `STM32F103` và các giới hạn kỹ thuật còn tồn tại. Toàn bộ số liệu khớp trực tiếp với các file JSON trong `experiments/results/`, `data/splits/dataset_freeze_manifest.json` và đặc tả chung `04_SPEC_HE_THONG_CANH_BAO_NGA.md`.

---

## 1. Kiến trúc khối AI biên và đối chiếu đặc tả `04_SPEC_HE_THONG_CANH_BAO_NGA.md`

Pipeline AI được chia thành 2 tầng xử lý nhân quả để chạy trực tiếp trên **`NVIDIA Jetson Nano 4GB` (`t210ref`, `L4T R32.7.5 / JetPack 4.6.5`, `Python 3.6.9`, `TensorRT 8.2.1`, `OpenCV 4.1.1 GStreamer: YES`)**, không cần cài `PyTorch`, `Ultralytics` hay `pycuda` lúc chạy thực tế:

1. **Đọc luồng video (`src/video_ingest.py`):**
   - Kết nối luồng phụ RTSP `/Streaming/Channels/102` của **`EZVIZ C6N Pro 2K 3MP` (`CS-C6N-R105-1L3WF`)** ở tỉ lệ gốc **`16:9` (`640×360 @ 15 FPS`)**, ưu tiên giải mã phần cứng **`GStreamer NVDEC` (`nvv4l2decoder` hỗ trợ `H.264` & `H.265/HEVC`)** trên Jetson và hỗ trợ Webcam USB (`--source 0`) làm dự phòng.
2. **Tiền xử lý và theo dõi đa người (`src/preprocessing.py`, `src/pose_tracker.py`):**
   - Đo độ sáng khung hình định kỳ `15` frame/lần (`~1 s`) để nhận biết phòng tối hồng ngoại `IR 850 nm` và tự động giảm ngưỡng phát hiện.
   - Dự đoán 17 khớp `COCO` bằng **`YOLOv8n-Pose` (`models/weights/yolov8n-pose-gen3-ft.onnx`, `IR=7, Opset=12`, kích thước `384×640`, `13.38 MB`)** qua **`TensorRT 8.2 FP16` (`ctypes libcudart.so.10.2`)** trên Jetson (hoặc `ONNX Opset-12` qua `OpenCV DNN` trên PC), kết hợp **`ByteTrack 2 tầng` bằng NumPy** và lọc **`SkeletonKalmanPreprocessor`** theo `timestamp_sec`.
3. **Quyết định té ngã bằng FSM và 1D-TCN (`src/features_17kp.py`, `src/fall_fsm.py`, `src/temporal_seq_net.py`, `src/online_fall_engine.py`):**
   - **Tầng 1 — `SpatiotemporalFallFSM` (quyết định chính):** Tính các đặc trưng bất biến khoảng cách (`v_y`, góc lưng `theta_torso` từ `0°..180°`, tỉ lệ `R_AR = W/H`, mức chuyển động `E_motion`), đếm đủ **100% thời gian nằm bất động `T_LIE`** theo `FR-01` (`2.0..5.0 s`, mặc định `2.1 s`), tích hợp **Smart 2-Point Bed ROI** (chỉ bỏ qua khi cả thân trên và thân dưới nằm trong vùng mặt nệm, mặc định `[]` để tránh mất cảnh báo khi chuyển phòng), kiểm tra tư thế chống tay plank chuẩn hóa theo chiều cao đứng (`is_plank_arm_propped`), bàn giao neo khi đổi `Track ID` muộn (`6.5 s`), và chỉ gửi `PERSON_UP` (`FR-03`) khi không còn người nào đang nằm sàn (`N_fallen == 0`) đủ `T_UP = 1.0 s`.
   - **Tầng 2 — `CausalFallTCN` chạy bằng NumPy (`models/checkpoints/causal_fall_tcn_gen5.npz`, `37.59 KB`):** Mạng tích chập nhân quả 1D (`W = 75` frame, đã gộp `BatchNorm`, sai số tối đa so với PyTorch `< 1e-5`), huấn luyện lại trên chuỗi pose `ONNX Opset-12` với nhãn thời gian đã sửa lỗi để xuất xác suất `p_fall` lên màn hình HUD và hỗ trợ lọc các ca trượt chậm.
4. **Giao tiếp `SPI1` sang `STM32F103C8T6` (`src/spi_packet.py`, `src/spi_master_driver.py`):**
   - Dùng khung **6 byte `CRC-8 (0x07)`** qua `/dev/spidev0.0` (`1 MHz, Mode 0`), `MISO Byte[3] = 0x00`, đồng bộ trạng thái `STM32` (`IDLE`, `WAIT_30S`, `ALARM_SMS`, `WAIT_ACK`, `RECOVERY`, `EXHAUSTED`), hỗ trợ cờ **`MISO_FLAG_ACK_RECEIVED = 0x04`** chốt tắt còi cho ca ngã hiện tại (không báo lại khi nhấn nút `PB1` hay khi nghẽn Wi-Fi RTSP `ARG = 2`), và tự gửi lại lệnh nếu `STM32` bị reset `IWDG`.

---

## 2. Dữ liệu thực nghiệm và cách chia tập Train / Val / Test

Dữ liệu được kiểm tra bằng [`scripts/verify_and_freeze_dataset.py`](../../scripts/verify_and_freeze_dataset.py) và lưu bảng mã băm `SHA-256` tại [`data/splits/dataset_freeze_manifest.json`](../../data/splits/dataset_freeze_manifest.json) (`all_checks_passed = true`, `0` file lỗi, `0` lỗi nhãn thời gian, `0` trùng `ID` hay trùng `SHA-256` giữa `Train / Val / Test`):

| Tập dữ liệu | Đặc trưng video | Quy mô và phân chia tập | Chuỗi pose `ONNX-12` |
| :--- | :--- | :--- | :---: |
| **`UR Fall Detection (URFD)`** | `640×480` (`30 -> 15 FPS`), phòng có sofa/thảm | **`70` video** (`30` ngã + `40` sinh hoạt): `27` Train / `14` Val / **`29` Test** | **`70 / 70`** (`urfd_onnx12_multitrack`) |
| **`GMDCSA-24` (4 phòng)** | **`640×360` (`16:9 @ 15 FPS`)**, khớp `EZVIZ C6N Pro 2K`, 4 phòng khác nhau | **`149` video** chia tách theo **Subject/Phòng**: `Train = Subject 1 & 2` (`78`: `39` ngã, `39` ADL, `14` tối) \| `Val = Subject 3` (`40`: `18` ngã, `22` ADL, `13` tối) \| **`Test = Subject 4`** (`31`: `11` ngã, `20` ADL, **`16` clip tắt đèn**) *(tổng **`43` clip tắt đèn**; tách riêng `11` clip ngã trên nệm giường; đã sửa 4 lỗi nhãn CSV: `s2_fall_10`, `s3_fall_01`, `s3_fall_16`, `s4_fall_15`)* | **`149 / 149`** (`gmdcsa24_onnx12_multitrack`) |
| **`spec_acceptance_16_9/`** *(Kiểm thử `04_SPEC`, tách khỏi Train/Val)* | **`640×360` (`16:9 @ 15 FPS`)** | **`10` video** lấy từ Subject 4 (`0` trùng `SHA-256` với `Train/Val`): `3` ngã đơn + **`2` ngã -> tự đứng dậy (`PERSON_UP`)** + **`1` cảnh 2 người (người ngã + người chăm sóc)** + `4` ADL (gồm 2 người và chống đẩy tối) | Chấm trực tiếp bằng `ONNX-12`: **`10/10` (`F1 = 100%, FAR = 0%, PERSON_UP = 2/2`)** |

- **Kiểm tra khả năng phát hiện khung xương của `yolov8n-pose-gen3-ft.onnx`:** Trên đường suy luận `ONNX Opset-12` (`13.38 MB`), tỉ lệ frame phát hiện được người đạt **`97.30%`** (`4,717 / 4,848` frame) ở **Phòng 3 (`Val`)** và **`92.67%`** (`3,502 / 3,779` frame) ở **Phòng 4 tắt đèn (`Test`)**, do đó giữ nguyên backbone này.
- **Huấn luyện lại `CausalFallTCN` trên cùng pipeline `ONNX Opset-12`:** Sau khi trích xuất đồng nhất `219/219` chuỗi `ONNX-12` và sửa 4 lỗi nhãn thời gian, mô hình `CausalFallTCN` (`37.59 KB`, chuẩn hóa `mean/std` chỉ tính trên `Train`, ngưỡng chọn trên `Val = 0.50`) cải thiện trên cả `Val` (`window_F1`: `0.8478 -> 0.8494`, `ADL_p90`: `0.103 -> 0.088`) và `Test` (`window_F1`: `0.7395 -> 0.7467`, `window_Recall`: `69.5% -> 76.1%`, `ADL_median`: `0.0179 -> 0.0163`).

---

## 3. Kết quả đánh giá định lượng (`ONNX Opset-12`)

Các phép đo bên dưới đều chạy trên cùng đường suy luận biên (`yolov8n-pose-gen3-ft.onnx` Opset-12 + `ByteTrack 2 tầng` + `SkeletonKalmanPreprocessor` + `OnlineUnifiedFallEngine`):

### 3.1. Kết quả trên tập URFD và 4 phòng gia đình GMDCSA-24 (`16:9`)

| Kịch bản kiểm thử | Cấu hình đánh giá | TP / Ngã | TN / ADL | FP | Accuracy | Precision | Recall | **F1-Score** | **FAR (Báo giả)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`URFD` — `G03 Varuni08`** *(Baseline)* | Test (`N = 29`) | `12/12` | `0/17` | `17` | `41.4%` | `41.4%` | `100.0%` | `58.5%` | **`100.0%`** |
| **`URFD` — `G02 AwaisShah75`** *(Baseline)* | Test (`N = 29`) | `0/12` | `14/17` | `3` | `48.3%` | `0.0%` | `0.0%` | `0.0%` | `17.6%` |
| **Pipeline nhóm — `URFD Test (N = 29)`** | Có Bed/Couch ROI (`T_LIE = 2.0 s`) | **`12/12`** | **`17/17`** | **`0`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** |
| **Pipeline nhóm — `URFD Test (N = 29)`** | Chưa khoanh Bed ROI | `12/12` | `16/17` | `1` *(sofa)* | `96.6%` | `92.3%` | `100.0%` | `96.0%` | `5.9%` |
| **Pipeline nhóm — `URFD Toàn tập (N = 70)`** | Có Bed/Couch ROI (`T_LIE = 2.0 s`) | **`30/30`** | **`40/40`** | **`0`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** |
| **Pipeline nhóm — `GMDCSA-24 (N = 32)`** | `16:9`, 7 clip tắt đèn, Live `2.1 s` | **`16/16`** | **`16/16`** | **`0`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** |
| **Pipeline nhóm — `GMDCSA-24 Train (Phòng 1 & 2)`** | ONNX-12, chưa Bed ROI, Live `2.1 s` | `33/36` | `38/39` | `1` *(chống đẩy)* | `94.7%` | `97.1%` | `91.7%` | **`94.3%`** | `2.6%` |
| **Pipeline nhóm — `GMDCSA-24 Val (Phòng 3)`** | ONNX-12, chưa Bed ROI, Live `2.1 s` | **`16/18`** | **`22/22`** | **`0`** | **`95.0%`** | **`100.0%`** | **`88.9%`** | **`94.1%`** | **`0.0%`** |
| **Pipeline nhóm — `GMDCSA-24 Test (Phòng 4 Tối)`** | ONNX-12, 16 clip tắt đèn, chưa Bed ROI | `6/10` | **`20/20`** | **`0`** | `86.7%` | **`100.0%`** | `60.0%` | **`75.0%`** | **`0.0%`** |
| **Pipeline nhóm — `Tổng hợp 4 Phòng (N = 145)`** | ONNX-12, chưa Bed ROI, Live `2.1 s` | **`55/64`** | **`80/81`** | **`1`** | **`93.1%`** | **`98.2%`** | **`85.9%`** | **`91.7%`** | **`1.23%`** |
| **Pipeline nhóm — `Bộ kiểm thử 04_SPEC (N = 10)`** | ONNX-12, gồm `PERSON_UP` & 2 người | **`6/6`** | **`4/4`** | **`0`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** |

Phân bố báo giả trên `81` clip sinh hoạt gia đình `16:9` (khi chưa khoanh Bed ROI): `0/34` đi lại/ngồi ghế/dùng laptop, `0/12` nằm ngủ trên giường, `0/11` cúi nhặt đồ, `0/11` ngồi sàn, `0/7` tập giãn cơ, `0/2` nằm nghỉ chậm trên sàn, và `1/4` chống đẩy (`0/3` chống đẩy ở Phòng 4). Với nhóm ngã sàn thuần (`fall_floor`, `61` clip), tỉ lệ Recall đạt **`54/61 = 88.5%`**.

### 3.2. Phân bố xác suất HUD của `CausalFallTCN` (`37.59 KB`)

| Tập kiểm thử (`ONNX-12`) | Trung vị ADL theo frame (`ADL_frame_median`) | Phân vị 90% ADL (`ADL_frame_p90`) | Đỉnh trung vị ca ngã (`Fall_clip_peak_median`) | Đỉnh thấp nhất ca ngã (`Fall_clip_peak_min`) |
| :--- | :---: | :---: | :---: | :---: |
| **`URFD Test (N = 29)`** | **`0.0133`** | `0.0672` | **`0.9864`** | `0.9017` |
| **`GMDCSA-24 Phòng 3 (Val, N = 40)`** | **`0.0090`** | `0.0235` | **`0.9675`** | `0.5881` |
| **`GMDCSA-24 Phòng 4 (Test Tối, N = 30)`** | **`0.0066`** | `0.0335` | **`0.9748`** | `0.6751` |

### 3.3. Kiểm tra vận hành liên tục, đa người, SPI1 và tài nguyên Jetson Nano 4GB

| Hạng mục kiểm tra (`experiments/results/realworld_deployment_readiness.json`) | Kết quả |
| :--- | :--- |
| **1. Chạy liên tục `46.9 s` (không reset engine) + SPI `STM32` + Nghẽn Wi-Fi RTSP** | **`7/7 PASS`**: ADL `0` FP -> Ngã #1 (`0x10`, `STM32 WAIT_30S`) -> Đứng dậy (`0x11`, `IDLE`) -> Chống đẩy `0` FP -> Ngã #2 + Bấm `PB1 ACK (0x04)` -> `10` nhịp nghẽn Wi-Fi `ARG=2` (giữ nguyên cờ `ACK`, không bật lại còi) -> Đứng dậy xóa `ACK` -> Ngã #3 cùng `ID=1` vẫn phát `0x10`. |
| **2. Xử lý 2 người trên video thật (`640×360`, ONNX Opset-12)** | **`PASS`**: Người ngã bên trái + người chăm sóc đi lại bên phải (`3` track đồng thời), `victim_fall_confirmed = True`, `caregiver_caused_false_person_up = False`; clip lưu tại `spec_acceptance_16_9/mp_fall_01_victim_and_caregiver.mp4`. |
| **3. Tương thích `Python 3.6.9` (`L4T R32.7.5`) và gói triển khai** | **`0` lỗi AST** (`0 dataclasses`, `0 future annotations`, `0 walrus`), không import `torch/ultralytics/pycuda` trong `dist/fall_ai_jetson_nano_r32_7_5.tar.gz` (`11.11 MB`, chuẩn dòng `LF`). |
| **4. Độ trễ hậu xử lý CPU (quỹ `15 FPS = 66.7 ms/frame`)** | **`~0.9–2.1 ms/frame`** (chiếm khoảng **`1.4–3.2%`** quỹ thời gian `15 FPS` cho toàn bộ `IR + Kalman + FSM + NumPy 1D-TCN + SPI CRC-8`). |
| **5. Bộ kiểm thử tự động (`tests/test_ai_pipeline.py`)** | **`43/43 PASS`** (gồm kiểm tra toàn vẹn dữ liệu `SHA-256`, bộ 10 clip `04_SPEC`, giải nén độc lập tarball Jetson và chạy thử `OnlineUnifiedFallEngine + JetsonSPIMaster`). |

---

## 4. Biểu đồ và video đối chiếu

- **Hiệu năng 4 phòng ONNX-12, phân bố 81 clip ADL và xác suất TCN:** [`final_ai_benchmark_overview.png`](./final_ai_benchmark_overview.png)
- **Độ trễ trên quỹ 15 FPS và tài nguyên Jetson Nano 4GB:** [`edge_latency_and_fps_benchmark.png`](./edge_latency_and_fps_benchmark.png)
- **Ảnh đối chiếu 4 phương pháp (`G01/G03/G02/Pipeline nhóm`):** [`real_video_4way_comparison.png`](../../reproduce_baseline/outputs/real_video_4way_comparison.png)
- **4 video `.mp4` so sánh (`2×2`):** `reproduce_baseline/outputs/videos/quad_compare_{fall-02, adl-10, adl-35, gmd_s4_fall_03}.mp4`
- **10 video `.mp4` kiểm thử `04_SPEC` (`FR-01 / FR-02 / FR-03`):** `data/raw_videos/spec_acceptance_16_9/`

---

## 5. Giới hạn thực tế và lưu ý khi lắp đặt / chạy demo

1. **Giới hạn độ dài clip ngắn và phòng tắt đèn không có IR ở Phòng 4 (`Recall = 6/10`):** Trong 4 ca bỏ sót ở Phòng 4, `gmd_s4_fall_06` có mô tả gốc là *"Falling (LS) on the bed from sitting on the bed"* (ngã ngay trên mặt giường), còn 3 clip `gmd_s4_fall_10`, `gmd_s4_fall_12`, `gmd_s4_fall_15` chỉ kéo dài `2.5–3.1 s` sau khi ngã trong phòng tắt đèn hoàn toàn không có hồng ngoại nên chưa tích lũy đủ liên tục `T_LIE = 2.1 s`. Trên camera thật `EZVIZ C6N Pro 2K` có LED hồng ngoại `IR 850 nm` tầm `10 m` và chạy liên tục không bị cắt clip, khả năng bám khớp sẽ ổn định hơn.
2. **Cách chọn vùng `Bed ROI`:** Khi chạy `--pick-bed-roi` (hoặc phím `b`), chỉ chọn đúng 4 góc mặt nệm giường, không kéo tràn ra phần sàn trước giường.
3. **Checklist nhanh trước khi chạy thực tế:**
   - **Nguồn Jetson Nano:** Dùng nguồn tròn `5V–4A` + cắm Jumper `J48` khi chạy `MAXN 10W`; nếu cắm tạm Micro-USB (`5W`) thì giữ `nvpmodel -m 1`.
   - **Camera EZVIZ:** Tắt tính năng **"Theo dõi chuyển động (Auto-Tracking)"** trong App EZVIZ để cố định góc nhìn và vùng `Bed ROI`.
   - **Dự phòng khi không có Wi-Fi:** Cắm Webcam USB chạy `--source 0 --edge-runtime --hw-spi --show`.
   - **Kiểm tra nhanh code & dữ liệu:** Chạy `scripts/verify_and_freeze_dataset.py --verify` và `tests/test_ai_pipeline.py` (`43/43 PASS`).
