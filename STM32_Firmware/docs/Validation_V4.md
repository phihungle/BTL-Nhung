# Kiểm thử V4
| Hạng mục | Kết quả |
|---|---|
| ARM GCC build | 0 errors, 0 warnings; text 8504, data 12, bss 1724 byte |
| Flash | Lần đầu verify failed; lần sau Verified OK |
| Heartbeat | RX 5A 00 00 00 60 A5; IDLE, HB_FAULT=0 sau khởi động |
| FALL | STATE=1, ACK_SEQ=1; người dùng xác nhận LED/còi hoạt động |
| UP, CRC sai, duplicate, nút, pause, selftest, 30 s | Đã thử trên V3; chưa xác nhận lại V4 |
| Timing chính xác, khung thiếu, watchdog, 330/630/930 s | Chưa xác nhận |
| Jetson và SIM thật | Chưa tích hợp |
| MISRA | Đã chạy; xem báo cáo |

ESP32 chỉ là Master giả lập, không phải sản phẩm của B. Không kèm code test Master. Adapter SMS offline không gửi tin. Không nghiệm thu hệ thống cứu hộ.
