# -*- coding: utf-8 -*-
"""
test_spi_loopback.py - Kiem tra cong SPI cua Jetson KHI CHUA NOI STM32.
Cach lam: thao STM32, noi tat MOSI (pin 19) voi MISO (pin 21) bang 1 day.
Chay:  sudo python3 test_spi_loopback.py
Dat: byte nhan ve == byte da gui, ca 100 lan.
"""
from spi_link import build_mosi, CMD_HEARTBEAT, open_spidev

spi = open_spidev(0, 0)

ok = 0
for i in range(100):
    tx = build_mosi(CMD_HEARTBEAT, 1, i & 0xFF)
    rx = spi.xfer2(list(tx))
    if rx == tx:
        ok += 1
spi.close()
print("Loopback dung: %d/100" % ok)
print("DAT" if ok == 100 else "KHONG DAT: kiem tra day pin 19-21, spi1 da bat chua, /dev/spidev0.0")
