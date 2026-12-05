# Hệ Thống Cảnh Báo Té Ngã 1 Camera (`Jetson + STM32F103`)

Bài tập lớn môn **Hệ Thống Nhúng** — Thiết kế hệ thống phát hiện té ngã từ 1 camera IP sẵn có, cảnh báo tại chỗ và tự động gửi tin nhắn SMS khẩn cấp cho người thân.

---

## 1. Cấu trúc hồ sơ trọng tâm

```text
BTL_HTNhung/
├── 01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx   # Khảo sát 3 phân khúc (Đắt–TB–Rẻ) -> Chọn Milesight BX108-A -> Kiến trúc & Thuật toán
├── 02_SURVEY_BAI_BAO_VA_GITHUB_TRONG_TAM.xlsx   # Khảo sát cân bằng Nhúng & AI: Sheet Nhúng STM32/SIM riêng + Sheet AI riêng + 8 Tổ hợp (4 Nhúng + 4 AI)
├── 03_MASTER_PLAN_KE_HOACH.xlsx                 # MASTER PLAN 7 công đoạn, Khảo sát chọn Kit + Đa phương án Module SIM & MISRA-C:2012
├── 04_SPEC_HE_THONG_CANH_BAO_NGA.md             # Đặc tả kỹ thuật hệ thống (Jetson + STM32F103) và đối sánh Milesight BX108-A
├── .gitignore
└── README.md
```

*(Lưu ý phân tách không gian làm việc: Kho Git gốc chỉ lưu bộ hồ sơ chuẩn dùng chung cho cả nhóm; thư mục `refs/` và không gian phát triển riêng của từng thành viên như `ai_model_workspace/` được tách độc lập hoàn toàn qua `.gitignore` để tránh xung đột dữ liệu, trọng số và code thử nghiệm cá nhân).*

---

## 2. Tóm tắt luồng 5 bước cốt lõi (`SPEC`)

1. **Phát hiện ngã (`FR-01`):** `Jetson` đọc luồng `RTSP H.264 (15 FPS)`, chạy `YOLOv8n-Pose (17 khớp COCO) + ByteTrack`, xác nhận ngã (`FALL_CONFIRMED`) khi có pha rơi nhanh chuyển sang nằm bất động liên tục `T_LIE = 2..5 s` ngoài vùng giường ngủ.
2. **Báo động tại chỗ (`FR-02`):** Truyền khung `SPI 6-byte CRC-8 (1 MHz)` sang `STM32F103`; bật ngay Còi `4 kHz` bíp kép và LED đỏ `2 Hz` trong `≤ 2 ms`.
3. **Cửa sổ tự hủy 30 giây (`FR-03`):** Trong `30 s` đầu, nếu người ngã tự đứng dậy đi lại (`PERSON_UP`) hoặc có người bấm nút `LOCAL_ACK (PB1)` → tắt còi/LED, không gửi SMS.
4. **Gửi SMS báo nguy (`FR-04`):** Hết `30 s` không đổi trạng thái, `STM32F103` điều khiển Module SIM 4G LTE Cat.1 (tương thích chung các mã nhóm đang khảo sát: `A7670C / A7680C / EC200U-CN`) qua `AT_SMS_SubFSM` bất đồng bộ (không chặn `IWDG`) gửi `SMS #1` tới người thân.
5. **Nhắc lại mỗi 300 giây & Xác nhận `ACK` (`FR-05`):** Nhắc lại tại `t0 + 330 s, 630 s, 930 s` (tối đa 3 lần); dừng ngay khi bấm nút `PB1` hoặc người thân nhắn trả lời `"ACK"` / gọi lại (`REMOTE_ACK`).
