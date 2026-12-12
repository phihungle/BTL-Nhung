# Mô Tả Tập Dữ Liệu & Phân Chia Train/Val/Test (`data/`)

Thư mục `data/` chứa các file danh sách chia tập dữ liệu (JSON) và bảng kiểm tra mã băm `SHA-256` tại [`splits/dataset_freeze_manifest.json`](./splits/dataset_freeze_manifest.json) cho 219 video benchmark (`70 URFD + 149 GMDCSA-24`, toàn bộ được trích xuất pose đồng nhất bằng `ONNX Opset-12`) cùng 10 clip kiểm thử chức năng `04_SPEC`. Các file nhị phân nặng (`.mp4`, `.npz`, `.csv`) được loại trừ khỏi Git qua `.gitignore`.

---

## 1. Thống kê các tập dữ liệu (`dataset_freeze_manifest.json` — `all_checks_passed = true`)

| Bộ dữ liệu | Độ phân giải & FPS | Số lượng clip | Phân chia tập (không trùng ID / không trùng `SHA-256`) | Chuỗi pose `ONNX-12` |
| :--- | :---: | :---: | :--- | :---: |
| **`URFD Cam0`** *(ĐH Rzeszów)* | `640×480` (`4:3`) @ `30 -> 15 FPS` | **`70`** (`30` ngã + `40` ADL) | `27 Train` / `14 Val` / **`29 Test`** ([urfd_real_splits.json](./splits/urfd_real_splits.json)) | **`70 / 70`** (`urfd_onnx12_multitrack`) |
| **`GMDCSA-24` (4 phòng)** | **`640×360` (`16:9`) @ `15 FPS`** *(trùng tỉ lệ luồng phụ `EZVIZ C6N Pro 2K`)* | **`149`** (`68` ngã sàn + `81` ADL; **`43` clip tắt đèn**: `14 Train / 13 Val / 16 Test`; tách riêng `11` clip ngã trên nệm giường) | **`Train` = Phòng 1 & 2 (`78`)** / **`Val` = Phòng 3 (`40`)** / **`Test` = Phòng 4 (`31`)** ([gmdcsa24_full_splits.json](./splits/gmdcsa24_full_splits.json)) | **`149 / 149`** (`gmdcsa24_onnx12_multitrack`) |
| **`spec_acceptance_16_9/`** *(Kiểm thử chức năng `04_SPEC`)* | **`640×360` (`16:9`) @ `15 FPS`** | **`10`** (`6` ngã gồm `2` đứng dậy `PERSON_UP` và `1` cảnh 2 người; `4` ADL gồm cảnh 2 người và chống đẩy tối) | Lấy từ **Subject 4 (tập Test)** — `0` trùng `SHA-256` với `Train / Val` ([manifest.json](./raw_videos/spec_acceptance_16_9/manifest.json)) | Chấm trực tiếp bằng `ONNX-12`: **`10/10` (`F1=100%, FAR=0%, PERSON_UP=2/2`)** |
| **`URFD Cam1`** *(Góc trần `90°`, chỉ lưu tham khảo)* | `640×480` @ `30 FPS` | `30` *(chỉ có nhãn ngã, `0` ADL)* | **Không dùng để huấn luyện** (khác góc treo tường nghiêng `15°–30°` của `04_SPEC`) | Lưu tham khảo |

### 4 lỗi nhãn thời gian trong file CSV gốc của `GMDCSA-24` đã được sửa lại:
1. **`gmd_s2_fall_10`** (`11.14 s`): File CSV ghi 2 đoạn `Falling (BW)[2 to 4]; Falling (SW)[4 to 11]` nhưng parser ban đầu chỉ lấy `[2..4]` (`2.0 s`) -> đã gộp lại thành **`[2.0..11.0]` (`9.0 s`)**.
2. **`gmd_s3_fall_01`** (`Val`, `3.81 s`): File CSV viết tắt `Fall (FW)[0 to 3]` thiếu `"ing"` nên bị parse thành `(0.0, 0.0)` -> đã sửa thành **`[0.0..3.0]` (`3.0 s`)**.
3. **`gmd_s4_fall_15`** (`Test`, `4.88 s`): File CSV ghi `Falling (FW); Sitting[0 to 1.7]` thiếu khung giờ sau `Falling` nên lấy nhầm đoạn ngồi `[0..1.7]` -> đã sửa thành **`[1.7..4.88]` (`3.18 s`)**.
4. **`gmd_s3_fall_16`** (`Val`, `6.08 s`): File CSV ghi `[1.8 to 7]` dài hơn thời lượng thật của video (`6.08 s`) -> đã giới hạn lại theo thời lượng thực **`[1.8..6.08]` (`4.28 s`)**.

---

## 2. Cấu trúc thư mục `data/`

```text
data/
├── README_DATA.md
├── raw_videos/
│   ├── urfd_rgb/                      # 70 video URFD Cam0 (640×480 @ 30 FPS)
│   ├── gmdcsa24_16_9/                 # 149 video 16:9 GMDCSA-24 (640×360 @ 15 FPS, 4 phòng, 43 clip tối)
│   ├── spec_acceptance_16_9/          # 10 video 16:9 kiểm thử FR-01/FR-02/FR-03 (PERSON_UP + 2 người) + custom_eval_report.json
│   ├── urfd_cam1_rgb/                 # 30 video góc trần 90° (chỉ tham khảo, không train)
│   └── custom_ezviz/                  # Thư mục lưu clip tự quay từ EZVIZ C6N Pro 2K tại phòng test
├── pose_sequences/
│   ├── urfd_onnx12_multitrack/        # 70/70 chuỗi pose trích xuất qua ONNX Opset-12
│   └── gmdcsa24_onnx12_multitrack/    # 149/149 chuỗi pose trích xuất qua ONNX Opset-12
└── splits/
    ├── dataset_freeze_manifest.json   # Bảng kiểm kê tổng hợp (SHA-256, 219/219 video & ONNX-12, all_checks_passed=true)
    ├── urfd_real_splits.json          # 70 clip URFD (kèm width/height/fps/frames/duration_sec/sha256_16)
    ├── gmdcsa24_full_splits.json      # 149 clip GMDCSA-24 đã sửa nhãn thời gian và gắn sha256_16
    └── gmdcsa24_external_test.json    # Tập đối chiếu 32 clip (8 clip × 4 phòng)
```

---

## 3. Lệnh kiểm tra dữ liệu và tự quay clip phòng thật

```powershell
# 1. Kiểm tra lại toàn vẹn 219 video + 219 pose ONNX-12 + 10 clip 04_SPEC (không trùng SHA-256):
.\.venv\Scripts\python.exe -B scripts\verify_and_freeze_dataset.py --verify

# 2. Chấm tự động bộ 10 clip kiểm thử chức năng 04_SPEC (FR-01/FR-02/FR-03):
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --eval-dir data\raw_videos\spec_acceptance_16_9

# 3. Xem demo trực tiếp clip Ngã -> Đứng dậy (PERSON_UP) và clip 2 người:
.\.venv\Scripts\python.exe -B src\pipeline_runner.py --source data\raw_videos\spec_acceptance_16_9\up_01_fall_then_standup_day.mp4 --edge-runtime --show
.\.venv\Scripts\python.exe -B src\pipeline_runner.py --source data\raw_videos\spec_acceptance_16_9\mp_fall_01_victim_and_caregiver.mp4 --edge-runtime --show

# 4. Quay thêm clip từ camera EZVIZ C6N Pro 2K tại phòng test (phím f/u/a/q) và chấm lại:
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --record --ezviz-ip 192.168.1.50 --ezviz-code ABCDEF --clip-sec 15
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --eval-dir data\raw_videos\custom_ezviz
```
