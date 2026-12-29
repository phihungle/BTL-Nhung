# -*- coding: utf-8 -*-
"""
test_spi_loopback.py - Kiem tra cong SPI cua Jetson KHI CHUA NOI STM32.
Cach lam: thao STM32, noi tat MOSI (pin 19) voi MISO (pin 21) bang 1 day.
Chay:  sudo python3 test_spi_loopback.py
Dat: byte nhan ve == byte da gui, ca 100 lan.
"""
# Lấy 3 thành phần cần thiết từ file thư viện spi_link.py:
#   - build_mosi: hàm đóng gói lệnh thành khung chuẩn 6 byte (SOF, CMD, ARG, SEQ, CRC, EOF)
#   - CMD_HEARTBEAT: hằng số mã lệnh Heartbeat (nhịp tim)
#   - open_spidev: hàm mở cổng phần cứng /dev/spidev trên Jetson
from spi_link import build_mosi, CMD_HEARTBEAT, open_spidev

# Mở cổng phần cứng SPI bus=0, dev=0 (tương ứng file thiết bị /dev/spidev0.0 trên Jetson Nano)
spi = open_spidev(0, 0)

# Biến đếm số khung truyền - nhận chính xác (gửi gì nhận nấy)
ok = 0

# Lặp thử nghiệm đúng 100 lần (i chạy từ 0 đến 99)
for i in range(100):
    # Đóng gói 1 khung 6 byte chuẩn MOSI:
    #   - lệnh: CMD_HEARTBEAT
    #   - tham số (arg): 1 (giả lập trạng thái có người)
    #   - số thứ tự (seq): i & 0xFF (đảm bảo luôn nằm gọn trong 8-bit: 0..255)
    tx = build_mosi(CMD_HEARTBEAT, 1, i & 0xFF)

    # Đẩy 6 byte tx ra chân MOSI, đồng thời đọc 6 byte rx từ chân MISO (pin 21).
    # list(tx) dùng để chuyển dữ liệu sang dạng danh sách số nguyên mà thư viện spidev yêu cầu.
    rx = spi.xfer2(list(tx))

    # So sánh gói nhận về (rx) có giống hệt gói gửi đi (tx) không.
    if rx == tx:
        ok += 1  # Đúng hoàn toàn cả 6 byte -> tăng bộ đếm thành công lên 1

# Đóng cổng /dev/spidev0.0 để giải phóng tài nguyên phần cứng cho Linux
spi.close()

# In kết quả thống kê số gói đúng trên tổng số 100 gói đã test
print("Loopback dung: %d/100" % ok)

# Đánh giá kết quả: chỉ khi đúng đủ cả 100/100 gói mới báo DAT.
# Nếu trượt -> gợi ý kiểm tra lại dây nối tắt pin 19-21, cấu hình bật SPI1, và quyền mở /dev/spidev0.0
print(
    "DAT"
    if ok == 100
    else "KHONG DAT: kiem tra day pin 19-21, spi1 da bat chua"
)
