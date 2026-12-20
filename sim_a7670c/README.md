# Module SIM 4G A7670C (SMS + VoLTE REMOTE_ACK) cho STM32F103C8T6

Driver giao tiếp Module SIM 4G LTE Cat.1 **SIMCom A7670C (VoLTE + SMS)** viết bằng `C99` tuân thủ `MISRA-C:2012`, **100% không chặn (`non-blocking`)** tương thích Watchdog `IWDG ~1 s`.

## 1. Cấu trúc thư mục

```text
sim_a7670c/
├── Inc/
│   ├── sim_config.h      # Cấu hình timeout, số lần retry và SĐT người thân
│   ├── ring_buffer.h     # Bộ đệm vòng tĩnh 256 byte (USART1 RX/TX)
│   └── drv_sim_at.h      # API điều khiển SIM A7670C
├── Src/
│   ├── ring_buffer.c     # Cài đặt Ring Buffer (không dùng malloc)
│   ├── drv_sim_at.c      # Khởi tạo AT, AT_SMS_SubFSM, URC Parser (+CMT/+CLIP)
│   └── usart1_ref.c      # Tham khảo cấu hình USART1 (115200 8N1) & ISR hook
└── README.md
```

## 2. Kết nối phần cứng (`STM32F103C8T6` ↔ `A7670C VXT V2.1`)

| Chân `STM32` | Kết nối tới `A7670C` | Ghi chú |
| :---: | :--- | :--- |
| **`PA9` (`USART1_TX`)** | Chân **`RXD`** (số 4) | `115200 bps 8N1` (bo VXT V2.1 có sẵn mạch dịch mức) |
| **`PA10` (`USART1_RX`)** | Chân **`TXD`** (số 3) | Nối thẳng trực tiếp |
| **`PB5`** (`GPIO_Output`, init `Low`) | Chân **`RST`** (số 5) qua trở `1.181 kΩ` + NPN **`2N3904`** (`E→GND, B→trở, C→RST`) | Reset cứng `200 ms` khi treo mạng |
| **`GND`** | Chân **`GND`** (số 6) + `OUT-` của `LM2596` | Nối chung mass (`Star-GND`) |
| **Nguồn `5.0 V` riêng** | `LM2596S (5.0 V ≥ 2 A)` + tụ `1000 µF` + `100 nF` $\rightarrow$ **Cổng `USB-C`** của `A7670C` | Tự động boot qua `USB_VBUS`, chống sụt áp reset MCU *(chân `7: 5V` header để trống)* |

## 3. Hướng dẫn tích hợp vào dự án STM32 (3 bước)

1. **Thêm file vào CMake / IDE:**
   - Thêm `Inc/` vào Include Paths và biên dịch 2 file `Src/ring_buffer.c`, `Src/drv_sim_at.c`.
   - Cập nhật SĐT người thân thật vào `APP_RELATIVE_PHONE` và `APP_RELATIVE_PHONE_LAST9` trong `Inc/sim_config.h` trước khi nạp mạch.
2. **Gắn ngắt `USART1_IRQHandler`** (trong `Core/Src/stm32f1xx_it.c`):
   ```c
   void USART1_IRQHandler(void)
   {
     drv_sim_at_usart1_isr();
     return;
   }
   ```
3. **Gọi trong khởi tạo và vòng lặp `1 ms`:**
   ```c
   /* Khi khởi động */
   drv_sim_at_init(g_tick_ms);

   /* Mỗi tick 1 ms (non-blocking, an toàn cho IWDG) */
   drv_sim_at_poll(g_tick_ms);
   if (drv_sim_at_take_remote_ack() != 0U) {
       /* Người thân đã nhắn "ACK"/"OK" hoặc gọi nhỡ VoLTE -> tắt báo động */
   }

   /* Khi cần gửi SMS cảnh báo hoặc SMS thu hồi */
   drv_sim_at_request_alert_sms(n_sms, elapsed_sec, g_tick_ms);
   drv_sim_at_request_recovery_sms(g_tick_ms);
   ```

## 4. Đặc thù đã kiểm chứng thực tế trên `A7670C`
- Dùng `AT+CSCS="IRA"` (firmware A7670C không hỗ trợ `"GSM"`), tắt `+CREG=0` / `+CEREG=0` tránh rác Ring Buffer.
- `URC Parser` so khớp **9 chữ số cuối** của SĐT (xử lý cả `0968...` lẫn `+84968...`) và tự gửi `AT+CHUP` cúp cuộc gọi VoLTE ngay sau khi nhận `+CLIP:`.
- Đã kiểm chứng tĩnh `Cppcheck --addon=misra` đạt **0 lỗi, 0 cảnh báo** và chạy thực tế gửi/nhận SMS + VoLTE trên mạng Viettel 4G.
