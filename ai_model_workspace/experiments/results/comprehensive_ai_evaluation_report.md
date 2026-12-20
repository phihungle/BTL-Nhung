# Báo Cáo Thực Nghiệm Khối AI Phát Hiện Té Ngã (`Jetson Nano 4GB + EZVIZ C6N Pro 2K + STM32F103`)

Tài liệu này tổng hợp kiến trúc pipeline AI, cơ sở dữ liệu thực nghiệm (**`319` video RGB người thật** từ 3 bộ dữ liệu học thuật độc lập: `219` video `URFD + GMDCSA-24` trích xuất đồng nhất bằng `ONNX Opset-12` + `100` video `CAUCAFall` kiểm định chéo Zero-Shot, cùng `10` kịch bản kiểm thử chức năng theo `04_SPEC`), kết quả định lượng không khoanh Bed ROI kèm khoảng tin cậy `95% CI`, kiểm thử giao tiếp `SPI1` với `STM32F103` và giới hạn kỹ thuật khách quan. Toàn bộ số liệu khớp trực tiếp với các file JSON trong `experiments/results/`, `data/splits/` và đặc tả `04_SPEC_HE_THONG_CANH_BAO_NGA.md`.

---

## 1. Kiến trúc khối AI biên và đối chiếu đặc tả `04_SPEC_HE_THONG_CANH_BAO_NGA.md`

Pipeline AI gồm 2 tầng xử lý nhân quả chạy trực tiếp trên **`NVIDIA Jetson Nano 4GB` (`t210ref`, `L4T R32.7.5 / JetPack 4.6.5`, `Python 3.6.9`, `TensorRT 8.2.1`, `OpenCV 4.1.1 GStreamer: YES`)**, không cần cài `PyTorch`, `Ultralytics` hay `pycuda` khi vận hành:

1. **Đọc luồng video (`src/video_ingest.py`):**
   - Kết nối luồng phụ RTSP `/Streaming/Channels/102` của **`EZVIZ C6N Pro 2K 3MP` (`CS-C6N-R105-1L3WF`)** ở tỉ lệ `16:9` (`640×360 @ 15 FPS`), ưu tiên giải mã phần cứng **`GStreamer NVDEC` (`nvv4l2decoder` hỗ trợ `H.264` & `H.265/HEVC`)** trên Jetson và hỗ trợ Webcam USB (`--source 0`) dự phòng.
2. **Tiền xử lý và theo dõi đa người (`src/preprocessing.py`, `src/pose_tracker.py`):**
   - Giám sát độ sáng khung hình định kỳ `15` frame/lần (`~1 s`) để nhận diện đêm tối hồng ngoại `IR 850 nm` và giảm ngưỡng phát hiện thích ứng.
   - Dự đoán 17 khớp `COCO` bằng **`YOLOv8n-Pose` (`models/weights/yolov8n-pose-gen3-ft.onnx`, `IR=7, Opset=12`, kích thước `384×640`, `13.38 MB`)** qua **`TensorRT 8.2 FP16` (`ctypes libcudart.so.10.2`)** trên Jetson (hoặc `ONNX Opset-12` trên PC), kết hợp **`ByteTrack 2 tầng` NumPy** và lọc **`SkeletonKalmanPreprocessor`** theo `timestamp_sec`.
3. **Quyết định té ngã hợp nhất `FSM + 1D-TCN` (`src/features_17kp.py`, `src/fall_fsm.py`, `src/temporal_seq_net.py`, `src/online_fall_engine.py`):**
   - **Tầng 1 — `SpatiotemporalFallFSM`:** Tính đặc trưng bất biến khoảng cách (`v_y`, góc lưng `theta_torso` trên miền `0°..180°`, tỉ lệ `R_AR = W/H`, năng lượng chuyển động `E_motion`), đếm đủ **100% `T_LIE`** theo `FR-01` (`2.0..5.0 s`, mặc định `2.1 s`), hỗ trợ **Smart 2-Point Bed ROI** (mặc định `[]` để tránh vùng mù khi chuyển phòng), kiểm tra tư thế chống tay plank (`is_plank_arm_propped`), bàn giao neo đổi `Track ID` (`6.5 s`), và chỉ phát `PERSON_UP` (`FR-03`) khi không còn người ngã (`N_fallen == 0`) đủ `T_UP = 1.0 s`.
   - **Tầng 2 — `CausalFallTCN` thuần NumPy (`models/checkpoints/causal_fall_tcn_gen5.npz`, `37.59 KB`):** Mạng tích chập nhân quả 1D (`W = 75` frame, gộp `BatchNorm`, sai số `< 1e-5` so với PyTorch), đồng xác nhận các ca ngã sập bất động đủ `100% T_LIE` khi phối cảnh góc camera làm che lấp hình chiếu 2D (ngoài Bed ROI, không chống tay plank) và hiển thị xác suất mượt `p_fall` lên HUD.
4. **Giao tiếp `SPI1` sang `STM32F103C8T6` (`src/spi_packet.py`, `src/spi_master_driver.py`):**
   - Khung **6 byte `CRC-8 (0x07)`** qua `/dev/spidev0.0` (`1 MHz, Mode 0`, kèm fallback `ioctl` chuẩn Python 3.6 không cần cài thêm gói `spidev`), tự đồng bộ `ACK_SEQ` (`MISO Byte[3]`) khi khởi động lại, đồng bộ 6 trạng thái `STM32` (`IDLE`, `WAIT_30S`, `ALARM_SMS`, `WAIT_ACK`, `RECOVERY`, `EXHAUSTED`), hỗ trợ cờ **`MISO_FLAG_ACK_RECEIVED = 0x04`** chốt tắt còi theo ca (`Episode ACK Latch`) và tự khôi phục khi `STM32` reset `IWDG`.

---

## 2. Cơ sở dữ liệu thực nghiệm (`319` video chuẩn + `10` kịch bản `04_SPEC`)

Toàn bộ dữ liệu được kiểm tra mã băm `SHA-256` chống trùng lặp giữa `Train / Val / Test` (`0` trùng `ID`, `0` trùng `SHA-256`, `0` lỗi nhãn thời gian):

| Tập dữ liệu | Đặc trưng góc máy & độ phân giải | Quy mô & Vai trò đánh giá | Trích xuất pose biên |
| :--- | :--- | :--- | :---: |
| **`UR Fall Detection (URFD)`** *(ĐH Rzeszów)* | `640×480` (`30 -> 15 FPS`), góc tường sáng có sofa | **`70` video** (`30` ngã + `40` ADL): `27` Train / `14` Val / **`29` Blind Test** | **`70 / 70`** (`ONNX-12`) |
| **`GMDCSA-24` (4 phòng gia đình)** | **`640×360` (`16:9 @ 15 FPS`)**, góc tường `15°–30°` khớp `EZVIZ C6N Pro 2K` | **`149` video** chia tách theo **Subject/Phòng**: `Train = Phòng 1 & 2` (`78`) \| `Val = Phòng 3` (`40`) \| **`Blind Test = Phòng 4`** (`31`, gồm `16` clip tắt đèn; tổng `43` clip tắt đèn; đã sửa 4 lỗi nhãn CSV gốc: `s2_fall_10`, `s3_fall_01`, `s3_fall_16`, `s4_fall_15`) | **`149 / 149`** (`ONNX-12`) |
| **`CAUCAFall`** *(ĐH Cauca, Data in Brief 2022)* | `720×480` (`20 -> 15 FPS`), **góc áp trần nghiêng sâu `~50°`**, clip dài `10–14 s` | **`100` video (`50` ngã 5 hướng + `50` ADL khó: Quỳ gối `Kneel`, Nhảy `Hop`, Cúi nhặt, Ngồi, Đi lại; `10` người mới hoàn toàn)** — **`100% Zero-Shot Blind Test`** (`0` mẫu trong Train/Val) | **`100 / 100`** (`yolov8n-pose-gen3-ft` + `ByteTrack`) |
| **`spec_acceptance_16_9/`** *(Kiểm thử chức năng `04_SPEC`, tách riêng)* | `640×360` (`16:9 @ 15 FPS`) | **`10` kịch bản chức năng** (`FR-01` ngã sáng/tối, `FR-02` ADL, `FR-03` ngã -> đứng dậy `PERSON_UP` và cảnh 2 người) — chấm riêng như **Functional Acceptance Test**, không tính vào chỉ số Accuracy | **`10 / 10 PASS`** (`PERSON_UP = 2/2`) |

- **Khả năng bám khung xương của `yolov8n-pose-gen3-ft.onnx` (`13.38 MB`):** tỉ lệ frame phát hiện được người đạt **`97.30%`** (Phòng 3 `GMDCSA-24`), **`92.67%`** (Phòng 4 tắt đèn `GMDCSA-24`) và **`87.60%`** (`CAUCAFall` Zero-Shot `100` video).

---

## 3. Kết quả đánh giá định lượng trên 3 bộ dữ liệu (`319` video, chưa khoanh Bed ROI)

Để đảm bảo số liệu **trung thực, không tô hồng bằng tập nhỏ hoặc khoanh vùng thủ công**, bảng chính dưới đây báo cáo kết quả trực tuyến ở cấu hình mặc định (**`bed_exclusion_polygons = []`**, **`T_LIE = 2.1 s`**, không cắt chọn tập con):

### 3.1. Bảng kết quả chính (Không Bed ROI, kèm đối chiếu Baseline công bằng & `95% CI`)

| Kịch bản / Tập kiểm thử | TP / Ngã | TN / ADL | FP | Accuracy | Precision | Recall | **F1-Score** | **FAR (Báo giả)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline:* `G03 Varuni08` — `URFD Blind Test (N = 29)` | `12/12` | `4/17` | `13` | `55.2%` | `48.0%` | `100.0%` | `64.9%` | `76.5%` |
| *Baseline:* `G02 AwaisShah75` *(Live `CONFIRMED_FALL` / cùng `EOF-Hold`)* — `URFD Test (N = 29)` | `1/12` *(11/12)* | `15/17` *(8/17)* | `2` *(9)* | `55.2%` *(65.5%)* | `33.3%` *(55.0%)* | `8.3%` *(91.7%)* | `13.3%` *(68.7%)* | `11.8%` *(52.9%)* |
| *Baseline:* `G03 Varuni08` — `GMDCSA-24 4 Phòng Live (N = 149)` | `68/68` | `32/81` | `49` | `67.1%` | `58.1%` | `100.0%` | `73.5%` | `60.5%` |
| *Baseline:* `G02 AwaisShah75` *(`CONFIRMED_FALL` / `FALL_DETECTED`)* — `GMDCSA-24 (N = 149)` | `23/68` *(68/68)* | `71/81` *(26/81)* | `10` *(55)* | `63.1%` *(63.1%)* | `69.7%` *(55.3%)* | `33.8%` *(100%)* | `45.5%` *(71.2%)* | `12.3%` *(67.9%)* |
| *Baseline:* `G03 Varuni08` — `CAUCAFall Zero-Shot (N = 100)` | `48/50` | `24/50` | `26` | `72.0%` | `64.9%` | `96.0%` | `77.4%` | `52.0%` |
| *Baseline:* `G02 AwaisShah75` *(`CONFIRMED_FALL` / `FALL_DETECTED`)* — `CAUCAFall (N = 100)` | `2/50` *(49/50)* | `48/50` *(4/50)* | `2` *(46)* | `50.0%` *(53.0%)* | `50.0%` *(51.6%)* | `4.0%` *(98.0%)* | `7.4%` *(67.6%)* | `4.0%` *(92.0%)* |
| **Model nhóm — `URFD Blind Test` (`N = 29`, 1 phòng sáng, `EOF-Hold`)** | `12/12` | `16/17` | `1` *(sofa)* | **`96.6%`** | `92.3%` | `100.0%` | **`96.0%`** | `5.9%` |
| **Model nhóm — `URFD Toàn tập` (`N = 70`, 1 phòng sáng, `EOF-Hold`)** | `30/30` | `37/40` | `3` *(sofa)* | **`95.7%`** | `90.9%` | `100.0%` | **`95.2%`** | `7.5%` |
| **Model nhóm — `GMDCSA-24 Val Phòng 3` (`N = 40`, Live, phòng mới)** | `16/18` | `22/22` | `0` | **`95.0%`** | `100.0%` | `88.9%` | **`94.1%`** | **`0.0%`** |
| **Model nhóm — `GMDCSA-24 Blind Test Phòng 4` (`N = 30`, Live, 16 clip tối)** | `7/10` | `20/20` | `0` | **`90.0%`** | `100.0%` | `70.0%` | **`82.4%`** | **`0.0%`** |
| **Model nhóm — `GMDCSA-24 Tổng 4 phòng 16:9` (`N = 145`, Live, 43 clip tối)** | **`57/64`** | **`80/81`** | **`1`** *(push-up)* | **`94.5%`** | **`98.3%`** | **`89.1%`** | **`93.4%`** | **`1.23%`** |
| **Model nhóm — `CAUCAFall Zero-Shot` (`N = 100`, Live, góc áp trần `~50°`)** | `22/50` | **`50/50`** | **`0`** | **`72.0%`** *(62.5–79.9%)* | **`100.0%`** | `44.0%` *(31.2–57.7%)* | **`61.1%`** *(45.9–73.4%)* | **`0.0%`** *(0.0–7.1%)* |
| **Model nhóm — `Gộp 3 Tập Blind Test Mù` (`N = 159`, chưa Bed ROI)** | **`41/72`** | **`86/87`** | **`1`** | **`79.9%`** *(73.0–85.4%)* | **`97.6%`** | `56.9%` *(45.4–67.7%)* | **`71.9%`** *(61.7–80.7%)* | **`1.15%`** *(0.2–6.2%)* |

> **Ghi chú đối chiếu công bằng với Baseline (`G02`, `G03`):**
> - **Vì sao `URFD` dùng `EOF-Hold`?** Các clip ngã `URFD` chỉ dài `1.8–3.2 s` (hết video chỉ `~0.8–1.4 s` sau khi chạm sàn), ngắn hơn ngưỡng đếm bất động `T_LIE = 2.0–2.1 s` nên ở chế độ Live không có `EOF-Hold`, cả model nhóm (`0/12` trên Test) lẫn `G02 CONFIRMED_FALL` (`1/12`) đều chưa kịp đếm hết `T_LIE`. Khi áp **cùng luật `EOF-Hold`** cho cả hai trên `URFD Test`, `G02` bắt được `11/12` ca ngã nhưng bị `9/17` báo giả (`FAR = 52.9%`, `F1 = 68.7%`), so với model nhóm `12/12` và chỉ `1/17` báo giả (`FAR = 5.9%`, `F1 = 96.0%`).
> - **Vì sao `G02 CONFIRMED_FALL` tụt Recall mạnh (`4.0%` trên `CAUCAFall`, `33.8%` trên `GMDCSA-24`)?** Trong mã nguồn gốc `G02_AwaisShah75/fall_detection_all_in_one.py` (dòng 460–470), điều kiện `angular_vel > 35°/s and angle < 55°` đặt lại `tracklet.state_timer = 0.0` liên tục mỗi khi khớp `YOLOv8-Pose` bị rung `~2.4°` trong lúc người đang nằm trên sàn (trung vị bị reset `5` lần/clip trên `CAUCAFall`), nên đồng hồ hiếm khi chạm đủ `1.5 s`. Nếu lấy ngay trạng thái `FALL_DETECTED` của `G02`, Recall lên `98–100%` nhưng `FAR` vọt lên `64.7–92.0%`.
> - **Bản chất `G03 Varuni08`:** Dùng 2 ngưỡng cứng đơn frame (`vertical_span < 1.2 * horizontal_span` hoặc `|shoulder_y - hip_y| < 40 px`), không lọc thời gian và không chuẩn hóa chiều cao người -> Recall rất cao (`96–100%`, trên `CAUCAFall` thậm chí `F1 = 77.4%` cao hơn model nhóm `61.1%`), nhưng báo giả `52.0–76.5%` mọi hoạt động cúi/ngồi/quỳ bình thường nên không thể vận hành thực tế.

> **Ghi chú phân tích chi tiết:**
> - **Tác dụng của `Bed ROI` khi lắp cố định trong phòng:** Trên tập `URFD`, cả `3/3` ca báo giả (`adl-31, adl-32, adl-35`) đều là hành động nằm ngả nhanh xuống sofa; khi khoanh `Bed ROI` trên ghế sofa thì `FP` giảm từ `1 -> 0` (Test `N = 29`) và `3 -> 0` (Full `N = 70`).
> - **Độ sạch báo giả trên tổng `131` clip sinh hoạt đa phòng (`81` GMDCSA-24 + `50` CAUCAFall, chưa Bed ROI):** chỉ dính **`1/131` báo giả (`FAR = 0.76%`)** — chặn `100%` các hành vi khó như quỳ gối (`0/10 Kneel`), nhảy tại chỗ (`0/10 Hop`), cúi nhặt đồ (`0/21`), ngồi sàn (`0/11`), nằm ngủ trên giường (`0/12`), đi lại/ngồi ghế (`0/54`), chỉ dính `1/4` tập chống đẩy.
> - **Tại sao `CAUCAFall` Zero-Shot có Recall thấp hơn (`44.0%`) so với `GMDCSA-24` (`89.1%`)?** `CAUCAFall` dùng camera áp trần góc chúc sâu `~50°` khác với góc tường `15°–30°` của `04_SPEC`: khi người ngã sấp thẳng dọc trục ống kính (`fall_forward: 3/10`), hình chiếu cơ thể vẫn dọc theo trục đứng của ảnh (`W/H ~ 0.65`); đồng thời nhiều clip nhóm `fall_sitting (1/10)` người diễn tiếp đất ở tư thế ngồi thẳng lưng chứ không nằm sàn. Tuy nhiên, việc kích hoạt đồng xác nhận `FSM + 1D-TCN` đã giúp nâng `CAUCAFall` F1 từ `48.5% -> 61.1%` và `GMDCSA-24` Phòng 4 F1 từ `75.0% -> 82.4%` mà **không phát sinh thêm bất kỳ báo giả nào**.

### 3.2. Phân bố xác suất HUD của `CausalFallTCN` (`37.59 KB` thuần NumPy)

| Tập kiểm thử (`ONNX-12`) | Trung vị ADL theo frame (`ADL_frame_median`) | Phân vị 90% ADL (`ADL_frame_p90`) | Đỉnh trung vị ca ngã (`Fall_clip_peak_median`) |
| :--- | :---: | :---: | :---: |
| **`URFD Test (N = 29)`** | `0.0133` | `0.0672` | `0.9864` |
| **`GMDCSA-24 Phòng 3 (Val, N = 40)`** | `0.0090` | `0.0235` | `0.9675` |
| **`GMDCSA-24 Phòng 4 (Test Tối, N = 30)`** | `0.0066` | `0.0335` | `0.9748` |
| **`CAUCAFall Zero-Shot (N = 100)`** | `0.0106` | `0.0394` | `0.6986` |

*(Theo khung cửa sổ `W = 75` frame trong `tcn_retrain_calibration.json`: `Val window_F1 = 0.8494`, `Blind Test window_F1 = 0.7467`, `Recall = 76.09%`.)*

### 3.3. Kiểm thử chức năng `04_SPEC`, vận hành liên tục `SPI1` và tài nguyên Jetson Nano 4GB

| Hạng mục kiểm thử | Kết quả |
| :--- | :--- |
| **1. Kiểm thử chức năng `04_SPEC` (`spec_acceptance_16_9/`, `10` kịch bản)** | **`10/10 PASS`**: `FR-01` ngã sáng/tối (`3/3`), `FR-02` sinh hoạt (`4/4`), `FR-03` ngã -> đứng dậy phát `0x11 PERSON_UP` (`2/2`), cảnh 2 người nạn nhân + người chăm sóc (`PASS`, không tắt nhầm báo động). |
| **2. Chạy liên tục `46.9 s` + SPI `STM32` + nghẽn Wi-Fi RTSP** | **`7/7 PASS`**: ADL `0` FP -> Ngã #1 (`0x10`, `WAIT_30S`) -> Đứng dậy (`0x11`, `IDLE`) -> Chống đẩy `0` FP -> Ngã #2 + `PB1 ACK (0x04)` -> `10` nhịp nghẽn Wi-Fi `ARG=2` (giữ nguyên `ACK`) -> Đứng dậy xóa `ACK` -> Ngã #3 cùng `ID=1` vẫn phát `0x10`. |
| **3. Tương thích `Python 3.6.9` (`L4T R32.7.5`) và gói triển khai** | **`0` lỗi AST**, không import `torch/ultralytics/pycuda` trong `dist/fall_ai_jetson_nano_r32_7_5.tar.gz` (`11.10 MB`, chuẩn dòng `LF`). |
| **4. Độ trễ hậu xử lý CPU (quỹ `15 FPS = 66.7 ms/frame`)** | **`~0.97 ms/frame`** (`p95 = 1.78 ms`, chiếm `~1.5%` quỹ thời gian `15 FPS`). |
| **5. Bộ kiểm thử tự động (`tests/test_ai_pipeline.py`)** | **`44/44 PASS`** (kiểm tra 17 khớp, FSM `T_LIE`, chống phát nhầm `PERSON_UP` khi mất dấu `>35 s`, đồng bộ `ACK_SEQ` SPI 6-byte, toàn vẹn `319` video và giải nén độc lập tarball Jetson). |

---

## 4. Biểu đồ và tệp đối chiếu (`300 DPI`)

- **Tổng quan 3 bộ dữ liệu (`319` video, chưa Bed ROI), 81 ADL slices & hiệu chuẩn TCN:** [`final_ai_benchmark_overview.png`](./final_ai_benchmark_overview.png)
- **Độ trễ trên quỹ `15 FPS` và tài nguyên Jetson Nano 4GB:** [`edge_latency_and_fps_benchmark.png`](./edge_latency_and_fps_benchmark.png)
- **Bảng ảnh đối chiếu 4 phương pháp trên video thật:** [`real_video_4way_comparison.png`](../../reproduce_baseline/outputs/real_video_4way_comparison.png)
- **File JSON kết quả gốc:** `standard_room_benchmarks.json`, `realworld_deployment_readiness.json`, `caucafall_zeroshot_benchmark.json`, `tcn_retrain_calibration.json`, `edge_latency_benchmark.json`.

---

## 5. Giới hạn kỹ thuật khách quan và hướng dẫn lắp đặt thực tế

1. **Phụ thuộc góc lắp đặt camera (đã chứng minh định lượng giữa `GMDCSA-24` vs `CAUCAFall`):** Mô hình đạt hiệu quả cao (`F1 = 93.4%`, `FAR = 1.23%`) ở **góc treo tường cao `2.3–3.0 m` nghiêng `15°–30°`** theo đúng `04_SPEC`; khi đặt góc áp trần quá dốc (`~50°` như `CAUCAFall`), Recall giảm xuống `44.0%` ở hướng ngã lao thẳng dọc trục ống kính (`fall_forward`), dù `FAR` vẫn giữ `0.0%`. **Khuyến nghị triển khai:** lắp `EZVIZ C6N Pro 2K` ở góc tường chéo phòng nghiêng `15°–30°`, tránh nhìn quá dốc thẳng đứng.
2. **Phòng tắt đèn không có IR (`GMDCSA-24` Phòng 4, `Recall = 70.0%`):** `3` ca bỏ sót gồm `1` ca ngã trên nệm giường (`s4_fall_06`) và `2` clip ngắn `2.8–3.18 s` tắt đèn hoàn toàn không có đèn IR. Camera thật `EZVIZ C6N Pro 2K` có LED `IR 850 nm` tầm `10 m` và chạy liên tục nên cải thiện rõ khả năng bám khớp ban đêm.
3. **Checklist trước khi chạy thực tế / bảo vệ:**
   - Dùng nguồn giắc tròn `5V–4A` + Jumper `J48` khi bật `MAXN 10W` trên Jetson Nano (giữ `nvpmodel -m 1` nếu cắm tạm Micro-USB).
   - Tắt hẳn **"Theo dõi chuyển động (Auto-Tracking)"** trên App EZVIZ và chỉ chọn đúng 4 góc mặt nệm khi dùng `--pick-bed-roi`.
   - Khi lắp tại phòng bảo vệ, chạy `scripts/record_and_eval_custom_room.py` quay thêm `10–15` clip thực tế để xác minh lại trên đúng góc máy thật.
