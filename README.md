# Hệ Thống Cảnh Báo Té Ngã 1 Camera (`Jetson Nano + STM32F103`)

Bài tập lớn môn **Hệ Thống Nhúng** — Thiết kế hệ thống phát hiện té ngã từ 1 camera IP sẵn có (`EZVIZ C6N Pro 2K`), cảnh báo tại chỗ bằng còi/đèn và tự động gửi tin nhắn SMS 4G khẩn cấp cho người thân.

---

## 1. Cấu trúc hồ sơ trọng tâm

```text
BTL_HTNhung/
├── 01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx   # Khảo sát 3 phân khúc (Đắt–TB–Rẻ) -> Chọn Milesight BX108-A -> So sánh 4 hướng thuật toán
├── 02_SURVEY_BAI_BAO_VA_GITHUB_TRONG_TAM.xlsx   # Khảo sát 10 tài liệu + 6 GitHub -> 5 Tổ hợp thực dùng (3 AI Jetson + 2 Nhúng STM32/SIM)
├── 03_MASTER_PLAN_KE_HOACH.xlsx                 # Master Plan 7 công đoạn, Khảo sát chọn Kit + Module SIM 4G & 5 Quy tắc C nhúng an toàn
├── 04_SPEC_HE_THONG_CANH_BAO_NGA.md             # Đặc tả kỹ thuật hệ thống (Chỉ tiêu FR/NFR rõ ràng, Alert_FSM 3 trạng thái, SPI1 & TC-01..TC-08)
├── ai_model_workspace/                          # Mã nguồn khối AI phát hiện té ngã trên Jetson Nano (YOLOv8n-Pose ONNX/TRT, FSM + 1D-TCN, SPI1)
├── .gitignore
└── README.md
```

*(Lưu ý quản lý dung lượng Git: Mã nguồn, file cấu hình, manifest chia dữ liệu, biểu đồ và báo cáo khối AI được lưu trong `ai_model_workspace/`; các file dung lượng lớn như `.venv/`, video `.mp4`, chuỗi pose `.npz`, trọng số `.pt/.onnx/.engine`, `dist/*.tar.gz` và `refs/` được bỏ qua trong `.gitignore`).*

---

## 2. Tóm tắt luồng 5 bước cốt lõi (`04_SPEC`)

1. **Phát hiện ngã (`FR-01`):** `Jetson Nano 4GB` đọc luồng phụ `RTSP H.264/H.265 (16:9, 640×360 @ 15 FPS)` từ `EZVIZ C6N Pro 2K`, chạy `YOLOv8n-Pose (TensorRT FP16) + ByteTrack + 1D-TCN`, phát `FALL_CONFIRMED (0x10)` khi có người chuyển qua pha rơi nhanh sang nằm bất động liên tục `T_LIE = 2,0..5,0 s` (mặc định `2,1 s`) ngoài vùng giường ngủ (`Bed ROI`).
2. **Báo động tại chỗ (`FR-02`):** Truyền khung `SPI1 6-byte CRC-8 (1 MHz, 15 Hz)` sang `STM32F103C8T6`; bật ngay Còi `4 kHz` bíp kép và LED đỏ `2 Hz` (`<= 5 ms` tại MCU, `< 100 ms` toàn tuyến).
3. **Cửa sổ tự hủy `30 giây` (`FR-03`):** Ở trạng thái `WAIT_30S`, nếu trong `30 s` đầu người ngã tự đứng dậy đi lại đủ `1,0 s` (`PERSON_UP`) hoặc có người nhấn nút cứng `PB1` (`LOCAL_ACK`) → tắt ngay còi/LED, về `IDLE`, **không gửi SMS**.
4. **Gửi `SMS #1` báo nguy (`FR-04`):** Hết `30 s ± 1 s` không đổi trạng thái, `STM32F103` sang `ALARM_SMS`, điều khiển Module SIM 4G LTE Cat.1 (`A7670C / A7680C / EC200U-CN`) qua `USART1` Ring Buffer `256 B` + `AT_SMS_SubFSM` không chặn `IWDG` gửi `SMS #1` (`<= 160 ký tự`) tới người thân.
5. **Nhắc lại mỗi `300 giây` & Xác nhận `ACK` (`FR-05`):** Gửi nhắc tại `t0 + 330 s, 630 s, 930 s` (tối đa `3 lần nhắc`, tổng `4 tin SMS`); dừng ngay còi/LED và mọi lượt nhắc khi nhấn nút `PB1`, người thân nhắn tin trả lời `"ACK"`, hoặc camera xác nhận `PERSON_UP`. Hỗ trợ cờ `#define DEMO_MODE` (`10 s / 30 s`) phục vụ trình diễn trực tiếp trên lớp.
