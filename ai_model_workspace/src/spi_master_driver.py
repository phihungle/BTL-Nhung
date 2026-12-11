#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Driver SPI Master (/dev/spidev0.0 @ 1 MHz) trên Jetson Nano và bộ giả lập STM32F103
(VirtualSTM32SlaveLoopback) để kiểm thử trên PC theo khung 6-byte CRC-8 (04_SPEC Mục 4).
"""

from typing import List, Optional

from .spi_packet import (
    MISO_FLAG_ACK_RECEIVED,
    MISO_FLAG_SIM_OK,
    SPIEventDispatcher,
    STM32_STATE_IDLE,
    STM32_STATE_RECOVERY,
    STM32_STATE_WAIT_30S,
    crc8_0x07,
    verify_miso_frame,
)


class VirtualSTM32SlaveLoopback(object):
    """Mô phỏng chính xác STM32F103 Alert_FSM 3 trạng thái & khung MISO 6-byte (Byte[3]=0x00) chuẩn Mục 4 SPEC."""

    def __init__(self, inject_corrupt_every_n: int = 0) -> None:
        self._state = STM32_STATE_IDLE  # 0=IDLE, 1=WAIT_30S, 2=ALARM_SMS
        self._flags = MISO_FLAG_SIM_OK  # b0 = SIM_OK (0x01)
        self._next_miso = self._build_miso()
        self._tx_count = 0
        self._inject_corrupt_every_n = inject_corrupt_every_n

    def simulate_user_ack_button(self) -> None:
        """Giả lập người nhà bấm nút PB1 (LOCAL_ACK) hoặc nhắn SMS 'ACK' (REMOTE_ACK) trên STM32."""
        self._state = STM32_STATE_IDLE
        self._flags |= MISO_FLAG_ACK_RECEIVED  # b2 = 0x04 theo đúng Mục 4.1 SPEC
        self._next_miso = self._build_miso()

    def simulate_iwdg_brownout_reset(self) -> None:
        """Giả lập STM32 bị sụt áp reset Watchdog IWDG về trạng thái khởi động gốc (STATE=0, mất cờ ACK)."""
        self._state = STM32_STATE_IDLE
        self._flags = MISO_FLAG_SIM_OK
        self._next_miso = self._build_miso()

    def _build_miso(self) -> List[int]:
        head = bytes([0x5A, self._state & 0xFF, self._flags & 0xFF, 0x00])
        return [head[0], head[1], head[2], head[3], crc8_0x07(head), 0xA5]

    def xfer2(self, mosi_6b: List[int]) -> List[int]:
        self._tx_count += 1
        miso_out = list(self._next_miso)

        rx = list(mosi_6b)
        if self._inject_corrupt_every_n > 0 and (self._tx_count % self._inject_corrupt_every_n == 0):
            rx[2] ^= 0xFF

        if len(rx) == 6 and rx[0] == 0xA5 and rx[5] == 0x5A and crc8_0x07(bytes(rx[:4])) == rx[4]:
            cmd = rx[1]
            arg = rx[2]
            if cmd == 0x10:
                if self._state == STM32_STATE_IDLE:
                    self._state = STM32_STATE_WAIT_30S
                    self._flags &= ~MISO_FLAG_ACK_RECEIVED
            elif cmd == 0x11:
                self._state = STM32_STATE_IDLE
                self._flags &= ~MISO_FLAG_ACK_RECEIVED
            elif cmd == 0x01 and self._state == STM32_STATE_IDLE and arg != 2:
                self._flags &= ~MISO_FLAG_ACK_RECEIVED

        self._next_miso = self._build_miso()
        return miso_out


class SPITransferRecord(object):
    def __init__(
        self,
        mosi_frame: List[int],
        miso_frame: List[int],
        miso_crc_valid: bool,
        stm32_state: int,
        stm32_flags: int,
        stm32_reserved: int = 0,
    ) -> None:
        self.mosi_frame = mosi_frame
        self.miso_frame = miso_frame
        self.miso_crc_valid = miso_crc_valid
        self.stm32_state = stm32_state
        self.stm32_flags = stm32_flags
        self.stm32_reserved = stm32_reserved


class JetsonSPIMaster(object):
    """Lớp giao tiếp SPI Master thống nhất (/dev/spidev0.0 trên Jetson hoặc Loopback trên PC)."""

    def __init__(
        self,
        bus: int = 0,
        device: int = 0,
        max_speed_hz: int = 1000000,
        use_hardware: bool = False,
        corrupt_every_n_loopback: int = 0,
    ) -> None:
        self._dispatcher = SPIEventDispatcher()
        self._prev_miso = None  # type: Optional[List[int]]
        self._hw_spi = None
        self._virtual_stm32 = VirtualSTM32SlaveLoopback(inject_corrupt_every_n=corrupt_every_n_loopback)
        self._desync_idle_streak = 0
        self._desync_active_streak = 0
        self._episode_acked = False

        if use_hardware:
            import spidev  # type: ignore

            spi = spidev.SpiDev()
            spi.open(bus, device)
            spi.max_speed_hz = max_speed_hz
            spi.mode = 0b00
            spi.bits_per_word = 8
            self._hw_spi = spi

    @property
    def episode_acked(self) -> bool:
        return self._episode_acked

    def send_ai_decision(self, cmd_byte: int, arg_byte: int, has_active_fall: bool = False) -> SPITransferRecord:
        # Nếu có ca ngã mới phát sinh (0x10) hoặc mọi người đã đứng dậy hết (not has_active_fall),
        # xóa chốt _episode_acked cũ để sẵn sàng cho chu kỳ bảo vệ mới.
        if cmd_byte == 0x10 or (not has_active_fall):
            self._episode_acked = False
            if not has_active_fall:
                self._desync_idle_streak = 0
        if has_active_fall:
            self._desync_active_streak = 0

        eff_cmd = cmd_byte
        eff_arg = arg_byte
        if eff_cmd == 0x01 and has_active_fall and (not self._episode_acked) and self._desync_idle_streak >= 2:
            eff_cmd = 0x10
            eff_arg = max(1, arg_byte if arg_byte != 0x0F else 1)
            self._desync_idle_streak = 0
        elif eff_cmd == 0x01 and (not has_active_fall) and self._desync_active_streak >= 2:
            eff_cmd = 0x11
            eff_arg = 0
            self._desync_active_streak = 0

        mosi = self._dispatcher.step(eff_cmd, eff_arg, self._prev_miso)
        if self._hw_spi is not None:
            miso = list(self._hw_spi.xfer2(list(mosi)))
        else:
            miso = self._virtual_stm32.xfer2(list(mosi))

        self._prev_miso = miso
        valid = verify_miso_frame(miso)
        stm32_state = miso[1] if valid else -1
        stm32_flags = miso[2] if valid else 0
        ack_received = (stm32_flags & MISO_FLAG_ACK_RECEIVED) != 0

        if valid and has_active_fall and ack_received:
            self._episode_acked = True
            self._desync_idle_streak = 0
        elif has_active_fall and (not self._episode_acked) and ((not valid) or stm32_state == STM32_STATE_IDLE):
            self._desync_idle_streak += 1
        else:
            self._desync_idle_streak = 0

        if (not has_active_fall) and valid and (stm32_state > STM32_STATE_IDLE) and (stm32_state != STM32_STATE_RECOVERY):
            self._desync_active_streak += 1
        else:
            self._desync_active_streak = 0

        return SPITransferRecord(
            mosi_frame=mosi,
            miso_frame=miso,
            miso_crc_valid=valid,
            stm32_state=stm32_state,
            stm32_flags=stm32_flags,
            stm32_reserved=miso[3] if valid else -1,
        )

    def close(self) -> None:
        if self._hw_spi is not None:
            self._hw_spi.close()
            self._hw_spi = None
