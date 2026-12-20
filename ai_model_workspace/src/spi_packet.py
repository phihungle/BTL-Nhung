#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đóng gói khung SPI 6-byte CRC-8 (0x07) đơn giản hóa (Mục 4 của 04_SPEC_HE_THONG_CANH_BAO_NGA.md):
- Tương thích 100% Python 3.6.9 (Jetson Nano) -> Python 3.14+.
- Khung MOSI (Jetson -> STM32): [0xA5, CMD, ARG, SEQ, CRC8, 0x5A]
  + CMD: 0x01 (HEARTBEAT), 0x10 (FALL_CONFIRMED), 0x11 (PERSON_UP)
- Khung MISO (STM32 -> Jetson): [0x5A, STATE, FLAGS, ACK_SEQ, CRC8, 0xA5]
  + STATE: 0 = IDLE, 1 = WAIT_30S (ALERT), 2 = ALARM_SMS (SENDING), 3 = WAIT_ACK, 4 = RECOVERY, 5 = EXHAUSTED
  + FLAGS: b0 (0x01) = SIM_OK, b1 (0x02) = SMS_BUSY, b2 (0x04) = ACK_RECEIVED, b3 (0x08) = FAULT_HB, b4..b7 = n_sms_sent
  + Byte[3] = ACK_SEQ (STM32_Firmware phản hồi SEQ sự kiện gần nhất, hoặc 0x00 khi khởi tạo / loopback đơn giản)
"""

from typing import List, Optional

MISO_FLAG_SIM_OK = 0x01
MISO_FLAG_SMS_BUSY = 0x02
MISO_FLAG_ACK_RECEIVED = 0x04
MISO_FLAG_FAULT_HB = 0x08

STM32_STATE_IDLE = 0
STM32_STATE_WAIT_30S = 1
STM32_STATE_ALARM_SMS = 2
STM32_STATE_WAIT_ACK = 3
STM32_STATE_RECOVERY = 4
STM32_STATE_EXHAUSTED = 5


def crc8_0x07(payload: bytes, poly: int = 0x07, init: int = 0x00) -> int:
    """Tính CRC-8 đa thức 0x07 (test vector chuẩn: crc8(b'123456789') == 0xF4)."""
    crc = init & 0xFF
    for b in payload:
        crc ^= int(b) & 0xFF
        for _ in range(8):
            crc = (((crc << 1) ^ poly) & 0xFF) if (crc & 0x80) else ((crc << 1) & 0xFF)
    return crc


def pack_mosi_frame(cmd: int, arg: int, seq: int, sof: int = 0xA5, eof: int = 0x5A) -> List[int]:
    """Đóng gói khung 6-byte [SOF=0xA5, CMD, ARG, SEQ, CRC8, EOF=0x5A]."""
    head = bytes([sof & 0xFF, cmd & 0xFF, arg & 0xFF, seq & 0xFF])
    return [head[0], head[1], head[2], head[3], crc8_0x07(head), eof & 0xFF]


def verify_miso_frame(rx: List[int], sof: int = 0x5A, eof: int = 0xA5) -> bool:
    """Kiểm tra tính toàn vẹn của khung phản hồi 6-byte từ STM32."""
    if len(rx) != 6 or rx[0] != sof or rx[5] != eof:
        return False
    return crc8_0x07(bytes(rx[:4])) == (rx[4] & 0xFF)


class SPIEventDispatcher(object):
    """Bộ đóng gói khung MOSI 6-byte với bộ đếm SEQ tăng theo sự kiện (phục vụ soi Logic Analyzer)."""

    def __init__(
        self,
        cmd_heartbeat: int = 0x01,
        mosi_sof: int = 0xA5,
        mosi_eof: int = 0x5A,
        miso_sof: int = 0x5A,
        miso_eof: int = 0xA5,
    ) -> None:
        self._cmd_hb = cmd_heartbeat
        self._mosi_sof = mosi_sof
        self._mosi_eof = mosi_eof
        self._miso_sof = miso_sof
        self._miso_eof = miso_eof
        self._seq = 0

    @property
    def current_seq(self) -> int:
        return self._seq

    def sync_seq(self, ack_seq: int) -> None:
        """Đồng bộ bộ đếm SEQ theo ACK_SEQ hiện hành của STM32 khi Jetson khởi động lại (tránh trùng SEQ cũ)."""
        self._seq = int(ack_seq) & 0xFF

    def step(self, decision_cmd: int, decision_arg: int, prev_miso_rx: Optional[List[int]] = None) -> List[int]:
        """Đóng gói khung MOSI 6-byte cho quyết định AI ở khung hiện tại (đồng bộ vòng kín xử lý ở JetsonSPIMaster)."""
        _ = prev_miso_rx
        if decision_cmd != self._cmd_hb:
            self._seq = (self._seq + 1) & 0xFF
        return pack_mosi_frame(decision_cmd, decision_arg, self._seq, self._mosi_sof, self._mosi_eof)
