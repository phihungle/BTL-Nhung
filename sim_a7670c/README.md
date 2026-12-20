# Khối Giao Tiếp Module SIM 4G A7670C (SMS & Cuộc Gọi VoLTE) cho STM32F103C8T6

Thư mục này chứa toàn bộ mã nguồn điều khiển **Module SIM 4G LTE Cat.1 (`SIMCom A7670C`)** phục vụ tính năng gửi tin nhắn **SMS cảnh báo khẩn cấp** và nhận **xác nhận từ xa (`REMOTE_ACK`)** qua SMS hoặc cuộc gọi nhỡ **VoLTE**.

Mã nguồn viết bằng ngôn ngữ `C99`, tuân thủ chuẩn **`MISRA-C:2012`**, hoạt động hoàn toàn **không chặn chương trình** (không dùng `delay`, an toàn cho bộ giám sát Watchdog `IWDG ~1 giây`).

---

## 1. Cấu trúc thư mục

```text
sim_a7670c/
├── Inc/
│   ├── sim_config.h      # Cấu hình thời gian chờ, số lần thử lại và SĐT người thân
│   ├── ring_buffer.h     # Bộ đệm vòng tĩnh 256 byte cho USART1 thu/phát
│   └── drv_sim_at.h      # Khai báo các hàm giao tiếp điều khiển Module SIM A7670C
├── Src/
│   ├── ring_buffer.c     # Cài đặt bộ đệm vòng (không dùng cấp phát động malloc)
│   ├── drv_sim_at.c      # Khởi tạo lệnh AT, gửi SMS không chặn, phân tích tin nhắn & cuộc gọi đến
│   └── usart1_ref.c      # Mẫu cấu hình USART1 (115200 8N1) và hàm ngắt để tham khảo khi ghép code
└── README.md             # Tài liệu giới thiệu và hướng dẫn tích hợp
```

---

## 2. Sơ đồ kết nối phần cứng (`STM32F103C8T6` ↔ `A7670C VXT V2.1`)

| Chân `STM32` | Nối tới `A7670C` | Ghi chú |
| :---: | :--- | :--- |
| **`PA9` (`USART1_TX`)** | Chân **`RXD`** (chân số 4) | Tốc độ `115200 bps 8N1` (bo `VXT V2.1` đã có sẵn mạch chuyển mức logic `3,3 V`) |
| **`PA10` (`USART1_RX`)** | Chân **`TXD`** (chân số 3) | Nối thẳng trực tiếp |
| **`PB5`** (Ngõ ra, mặc định mức Thấp) | Chân **`RST`** (chân số 5) qua điện trở `1,181 kΩ` + Transistor NPN **`2N3904`** (`E→GND`, `B→trở`, `C→RST`) | Kích xung `200 ms` để khởi động lại cứng Module SIM khi bị treo mạng |
| **`GND`** | Chân **`GND`** (chân số 6) + cực âm `OUT-` của mạch hạ áp `LM2596` | Nối chung đường mass (`Star-GND`) giữa toàn bộ các khối |
| **Nguồn `5,0 V` tách riêng** | Mạch hạ áp `LM2596S (5,0 V, dòng ≥ 2 A)` + tụ lọc `1000 µF` + `100 nF` → **Cổng `USB-C`** của `A7670C` | Giúp Module SIM tự khởi động ổn định và chống sụt áp làm reset `STM32` *(chân `7: 5V` trên hàng rào xanh để trống)* |

---

## 3. Hướng dẫn tích hợp vào dự án chung (3 bước)

### Bước 1: Thêm mã nguồn và điền số điện thoại
- Thêm thư mục `sim_a7670c/Inc` vào danh sách đường dẫn file tiêu đề (Include Paths) của dự án.
- Biên dịch thêm 2 file nguồn: `sim_a7670c/Src/ring_buffer.c` và `sim_a7670c/Src/drv_sim_at.c`.
- Mở file `Inc/sim_config.h`, thay thế `xxxxxx` bằng số điện thoại người thân thực tế tại 2 dòng `APP_RELATIVE_PHONE` và `APP_RELATIVE_PHONE_LAST9` trước khi nạp xuống mạch.

### Bước 2: Gắn hàm xử lý ngắt `USART1`
Trong file `Core/Src/stm32f1xx_it.c`, gọi hàm `drv_sim_at_usart1_isr()` ở đầu hàm ngắt `USART1_IRQHandler`:
```c
void USART1_IRQHandler(void)
{
  drv_sim_at_usart1_isr();
  return;
}
```

### Bước 3: Khởi tạo và gọi trong vòng lặp chính `1 ms`
```c
/* 1. Gọi 1 lần lúc khởi động hệ thống */
drv_sim_at_init(g_tick_ms);

/* 2. Gọi định kỳ mỗi 1 ms trong vòng lặp chính (không chặn IWDG) */
drv_sim_at_poll(g_tick_ms);

/* Kiểm tra xem người thân đã xác nhận từ xa chưa (nhắn "ACK"/"OK" hoặc gọi nhỡ VoLTE) */
if (drv_sim_at_take_remote_ack() != 0U)
{
    /* Thực hiện tắt còi, tắt LED và dừng các lượt nhắc SMS */
}

/* 3. Gọi khi cần gửi tin nhắn cảnh báo ngã hoặc tin nhắn báo đã an toàn */
drv_sim_at_request_alert_sms(so_thu_tu_tin, thoi_gian_da_troi_qua_giay, g_tick_ms);
drv_sim_at_request_recovery_sms(g_tick_ms);
```

---

## 4. Lưu ý kỹ thuật đã kiểm chứng thực tế trên `A7670C`

- **Bảng mã tin nhắn:** `A7670C` sử dụng lệnh `AT+CSCS="IRA"` (không hỗ trợ tham số `"GSM"`), đồng thời tắt thông báo trạng thái trạm phát tự nhảy (`AT+CREG=0`, `AT+CEREG=0`) để tránh làm tràn bộ đệm nhận.
- **Nhận xác nhận 2 chiều (`REMOTE_ACK`):**
  - **Qua SMS (`+CMT:`):** Tự động đọc 2 dòng liên tiếp, xác thực đúng số người thân và kiểm tra nội dung chứa `"ACK"` hoặc `"OK"` (không phân biệt chữ hoa/thường).
  - **Qua cuộc gọi nhỡ VoLTE (`+CLIP:`):** Tự động so khớp **9 chữ số cuối** của số điện thoại (nhận diện chuẩn cả đầu `0968...` lẫn `+84968...`), bật cờ xác nhận và gửi lệnh `AT+CHUP` cúp máy ngay để không tốn cước gọi.
- **Yêu cầu SIM lắp vào mạch:** Dùng SIM 4G LTE, đã tắt mã khóa PIN, còn tiền gửi SMS và đã kích hoạt dịch vụ VoLTE của nhà mạng (nếu sử dụng xác nhận bằng cuộc gọi nhỡ).
- **Kết quả kiểm chứng:** Đạt **0 lỗi, 0 cảnh báo** khi kiểm tra tĩnh bằng `Cppcheck --addon=misra`; đã kiểm thử thực tế thành công gửi SMS, nhận phản hồi SMS/VoLTE trên mạng Viettel 4G và chạy thử lại khi lỗi mạng không làm Watchdog `IWDG` khởi động lại chip.
