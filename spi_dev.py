# -*- coding: utf-8 -*-
"""
spi_dev.py - Thay the thu vien `spidev` khi Jetson KHONG co internet de cai.
Chi dung thu vien chuan cua Python 3.6 (os, fcntl, ctypes, struct), goi thang /dev/spidevX.Y.

Cung giao dien nho nhat cua spidev: open(), close(), max_speed_hz, mode, xfer2().
Cac ma lenh ioctl lay theo linux/spi/spidev.h:
  SPI_IOC_WR_MODE          = _IOW('k', 1, __u8)   = 0x40016B01
  SPI_IOC_WR_BITS_PER_WORD = _IOW('k', 3, __u8)   = 0x40016B03
  SPI_IOC_WR_MAX_SPEED_HZ  = _IOW('k', 4, __u32)  = 0x40046B04
  SPI_IOC_MESSAGE(1)       = _IOW('k', 0, char[32]) = 0x40206B00   (struct spi_ioc_transfer = 32 byte)
"""
import ctypes
import fcntl
import os
import struct

_IOC_WRITE = 1
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = 8
_IOC_SIZESHIFT = 16
_IOC_DIRSHIFT = 30


def _iow(ioc_type, nr, size):
    """Cach linux dinh nghia _IOW(type, nr, size) tren ARM64/x86."""
    return ((_IOC_WRITE << _IOC_DIRSHIFT) | (size << _IOC_SIZESHIFT) |
            (ord(ioc_type) << _IOC_TYPESHIFT) | (nr << _IOC_NRSHIFT))


SPI_IOC_WR_MODE = _iow('k', 1, 1)
SPI_IOC_WR_BITS_PER_WORD = _iow('k', 3, 1)
SPI_IOC_WR_MAX_SPEED_HZ = _iow('k', 4, 4)

# struct spi_ioc_transfer: tx_buf u64, rx_buf u64, len u32, speed_hz u32,
# delay_usecs u16, bits_per_word u8, cs_change u8, tx_nbits u8, rx_nbits u8, pad u16
_XFER_FMT = "=QQIIHBBBBH"
_XFER_SIZE = struct.calcsize(_XFER_FMT)          # phai = 32
SPI_IOC_MESSAGE_1 = _iow('k', 0, _XFER_SIZE)


class SpiDev(object):
    def __init__(self):
        self._fd = None
        self._speed = 0
        self._mode = 0

    def open(self, bus, dev):
        self._fd = os.open("/dev/spidev%d.%d" % (bus, dev), os.O_RDWR)
        fcntl.ioctl(self._fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("=B", 8))

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    @property
    def max_speed_hz(self):
        return self._speed

    @max_speed_hz.setter
    def max_speed_hz(self, hz):
        fcntl.ioctl(self._fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("=I", hz))
        self._speed = hz

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        fcntl.ioctl(self._fd, SPI_IOC_WR_MODE, struct.pack("=B", value))
        self._mode = value

    def xfer2(self, data):
        """Gui list byte, nhan lai list byte cung do dai. CS nha len sau khi xong ca khung."""
        n = len(data)
        tx = (ctypes.c_uint8 * n)(*data)
        rx = (ctypes.c_uint8 * n)()
        msg = struct.pack(_XFER_FMT, ctypes.addressof(tx), ctypes.addressof(rx),
                          n, self._speed, 0, 8, 0, 0, 0, 0)
        fcntl.ioctl(self._fd, SPI_IOC_MESSAGE_1, msg)
        return list(rx)
