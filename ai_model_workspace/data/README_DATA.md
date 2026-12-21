# Mô Tả Tập Dữ Liệu & Phân Chia Train/Val/Test (`data/`)

Thư mục `data/` quản lý danh sách chia tập dữ liệu (`JSON`) và bảng mã băm `SHA-256` cho tổng cộng **`319` video RGB người thật** từ **3 bộ dữ liệu kiểm định độc lập** (`70 URFD + 149 GMDCSA-24 + 100 CAUCAFall Zero-Shot`), **`32` video đa phòng `Le2i / ImViA`** bổ sung riêng cho tập huấn luyện `1D-TCN` (`0` trùng `SHA-256` với các tập kiểm định), cùng `10` kịch bản kiểm thử chức năng theo đặc tả `04_SPEC`. Toàn bộ tệp nhị phân lớn (`.mp4`, `.avi`, `.npz`, `.csv`) được loại trừ khỏi Git qua `.gitignore`.

---

## 1. Thống kê các tập dữ liệu (`319` video kiểm định + `32` video Train bổ sung + `10` kịch bản `04_SPEC`)

| Bộ dữ liệu | Độ phân giải & góc máy | Số lượng clip | Phân chia tập (không trùng ID / không trùng `SHA-256`) | Chuỗi pose biên |
| :--- | :---: | :---: | :--- | :---: |
| **`URFD Cam0`** *(ĐH Rzeszów)* | `640×480` (`4:3`) @ `30 -> 15 FPS`, góc tường sáng | **`70`** (`30` ngã + `40` ADL) | `27 Train` / `14 Val` / **`29 Blind Test`** ([urfd_real_splits.json](./splits/urfd_real_splits.json)) | **`70 / 70`** (`urfd_onnx12_multitrack`) |
| **`GMDCSA-24` (4 phòng)** | **`640×360` (`16:9`) @ `15 FPS`**, góc tường `15°–30°` khớp `EZVIZ C6N Pro 2K` | **`149`** (`68` ngã sàn + `81` ADL; **`43` clip tắt đèn**: `14 Train / 13 Val / 16 Test`) | **`Train` = Phòng 1 & 2 (`78`)** / **`Val` = Phòng 3 (`40`)** / **`Blind Test` = Phòng 4 (`31`)** ([gmdcsa24_full_splits.json](./splits/gmdcsa24_full_splits.json)) | **`149 / 149`** (`gmdcsa24_onnx12_multitrack`) |
| **`CAUCAFall`** *(ĐH Cauca, Data in Brief 2022)* | `720×480` @ `20 -> 15 FPS`, góc áp trần nghiêng sâu `~50°`, clip dài `10–14 s` | **`100`** (`50` ngã 5 hướng + `50` ADL khó: `Kneel`, `Hop`, `Pick up`, `Sit`, `Walk`; `10` người mới) | **`100% Zero-Shot Blind Test`** (`0` mẫu trong Train/Val, `0` trùng `SHA-256` — [caucafall_zeroshot_splits.json](./splits/caucafall_zeroshot_splits.json)) | **`100 / 100`** (`caucafall_onnx12_multitrack`) |
| **`Le2i / ImViA` (6 phòng)** *(Charfi et al., 2013)* | `640×360` (`16:9`) @ `25 -> 15 FPS`, 6 phòng (`Home_01/02`, `Coffee_room_01/02`, `Office`, `Lecture_room`) | **`32`** (`20` ngã + `12` ADL) | **Chỉ dùng huấn luyện `1D-TCN`** (`0%` đụng vào tập Val/Test — [le2i_train_splits.json](./splits/le2i_train_splits.json)) | **`32 / 32`** (`le2i_onnx12_multitrack`) |
| **`spec_acceptance_16_9/`** *(Kiểm thử chức năng `04_SPEC`)* | `640×360` (`16:9`) @ `15 FPS` | **`10`** (`FR-01` ngã, `FR-02` ADL, `FR-03 PERSON_UP 2/2` & 2 người) | Tách riêng làm **Functional Acceptance Test** (không tính vào chỉ số Accuracy) | **`10 / 10 PASS`** |

### 4 lỗi nhãn thời gian trong file CSV gốc của `GMDCSA-24` đã được sửa trước khi chốt dữ liệu:
1. **`gmd_s2_fall_10`** (`11.14 s`): Gộp 2 đoạn liên tiếp `[2..4]` và `[4..11]` thành **`[2.0..11.0]` (`9.0 s`)**.
2. **`gmd_s3_fall_01`** (`Val`, `3.81 s`): Sửa lỗi viết tắt `Fall (FW)[0 to 3]` từ `(0.0, 0.0)` thành **`[0.0..3.0]` (`3.0 s`)**.
3. **`gmd_s4_fall_15`** (`Test`, `4.88 s`): Sửa lỗi lệch mốc ngồi `[0..1.7]` thành khoảng ngã thật **`[1.7..4.88]` (`3.18 s`)**.
4. **`gmd_s3_fall_16`** (`Val`, `6.08 s`): Kẹp mốc dư `[1.8..7.0]` về đúng độ dài video **`[1.8..6.08]` (`4.28 s`)**.

---

## 2. Lệnh kiểm tra toàn vẹn dữ liệu & chạy kiểm định chéo

```powershell
# 1. Kiểm tra toàn vẹn 219 video URFD + GMDCSA-24 & 10 clip 04_SPEC (SHA-256 Zero-Leakage):
.\.venv\Scripts\python.exe -B scripts\verify_and_freeze_dataset.py --verify

# 2. Chạy kiểm định Zero-Shot trên 100 video CAUCAFall & tổng hợp 159 video Blind Test (95% CI):
.\.venv\Scripts\python.exe -B scripts\evaluate_caucafall_zeroshot.py

# 3. Quay thêm clip thực tế từ EZVIZ C6N Pro 2K tại phòng bảo vệ (phím f/u/a/q) và tự chấm:
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --record --ezviz-ip 192.168.1.50 --ezviz-code ABCDEF --clip-sec 15
.\.venv\Scripts\python.exe -B scripts\record_and_eval_custom_room.py --eval-dir data\raw_videos\custom_ezviz
```
