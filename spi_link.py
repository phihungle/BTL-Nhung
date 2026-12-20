# -*- coding: utf-8 -*-
"""
spi_link.py - Jetson Nano (SPI Master) <-> STM32F103 (SPI Slave), khung 6 byte CRC-8.
Theo SPEC muc 4.5. Viet cho Python 3.6 (JetPack 4.x tren Jetson Nano).

Nguyen tac:
  * Moi khung hinh (15 Hz) gui 1 khung 6 byte: vua la Heartbeat vua mang su kien.
  * Su kien (FALL_CONFIRMED, PERSON_UP, SELFTEST) tang SEQ, gui lai den khi STM32 bao ACK_SEQ == SEQ.
  * MISO tra ve la anh chup TRUOC khi STM32 xu ly khung hien tai (pipeline 2 nhip):
    gui su kien o khung k -> doc ACK_SEQ o khung k+1; neu chua khop -> gui lai o khung k+2.
"""
import threading
import time
from collections import deque

# ---- Hang so khung (SPEC 4.5) ----
FRAME_LEN = 6
SOF_MOSI, EOF_MOSI = 0xA5, 0x5A
SOF_MISO, EOF_MISO = 0x5A, 0xA5
CRC8_POLY, CRC8_INIT = 0x07, 0x00

CMD_HEARTBEAT = 0x01
CMD_FALL_CONFIRMED = 0x10
CMD_PERSON_UP = 0x11
CMD_SELFTEST = 0x20
EVENT_CMDS = (CMD_FALL_CONFIRMED, CMD_PERSON_UP, CMD_SELFTEST)

PRESENCE_NONE, PRESENCE_NORMAL, PRESENCE_LYING = 0, 1, 2

# ---- Tham so thoi gian ----
FRAME_HZ = 15                          # = FPS camera (SPEC muc 5)
SPI_SPEED_HZ = 1000000                 # 1 MHz (SPEC muc 4.5)
WARN_EVERY_ATTEMPTS = 15               # 15 khung = T_HB (1000 ms) / 66,7 ms


def crc8(data):
    """CRC-8 da thuc 0x07, init 0x00. crc8(b'123456789') == 0xF4."""
    crc = CRC8_INIT
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ CRC8_POLY) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def build_mosi(cmd, arg, seq):
    body = [SOF_MOSI, cmd & 0xFF, arg & 0xFF, seq & 0xFF]
    return body + [crc8(body), EOF_MOSI]


def parse_miso(rx):
    """Tra ve dict neu khung MISO hop le, nguoc lai None."""
    if rx is None or len(rx) != FRAME_LEN:
        return None
    if rx[0] != SOF_MISO or rx[5] != EOF_MISO:
        return None
    if crc8(rx[0:4]) != rx[4]:
        return None
    flags = rx[2]
    return {
        "state": rx[1],
        "flags": flags,
        "sim_ok": bool(flags & 0x01),
        "sms_busy": bool(flags & 0x02),
        "ack_received": bool(flags & 0x04),
        "fault_hb": bool(flags & 0x08),
        "n_sms_sent": flags >> 4,
        "ack_seq": rx[3],
    }


def open_spidev(bus=0, dev=0, speed_hz=SPI_SPEED_HZ):
    """Mo /dev/spidevBUS.DEV, Mode 0 (CPOL=0, CPHA=0). Dung `spidev` neu co, khong thi dung spi_dev.py."""
    try:
        import spidev
        spi = spidev.SpiDev()
    except ImportError:
        from spi_dev import SpiDev
        spi = SpiDev()
    spi.open(bus, dev)
    spi.max_speed_hz = speed_hz
    spi.mode = 0b00
    return spi


class _PendingEvent(object):
    def __init__(self, cmd, arg, seq, done):
        self.cmd = cmd
        self.arg = arg
        self.seq = seq
        self.done = done              # threading.Event, bao cho nguoi goi khi da ACK
        self.attempts = 0
        self.awaiting_check = False   # khung tiep theo la khung doc ACK


class SpiLink(object):
    def __init__(self, spi=None, bus=0, dev=0, speed_hz=SPI_SPEED_HZ, frame_hz=FRAME_HZ):
        if spi is None:
            spi = open_spidev(bus, dev, speed_hz)
        self._spi = spi
        self._period = 1.0 / frame_hz
        self._lock = threading.Lock()
        self._queue = deque()
        self._current = None
        self._presence = PRESENCE_NONE
        self._seq = 0
        self._status = None
        self._stop = threading.Event()
        self._thread = None
        self.stats = {"frames": 0, "miso_bad": 0, "event_retx": 0, "events_acked": 0}

    # ---------- API cho chuong trinh AI ----------
    def set_presence(self, value):
        """ARG cua Heartbeat: 0 khong co nguoi, 1 binh thuong, 2 dang co nguoi nam."""
        with self._lock:
            self._presence = value

    def send_event(self, cmd, arg=0):
        """Xep hang 1 su kien. Tra ve threading.Event, duoc set khi STM32 da ACK."""
        if cmd not in EVENT_CMDS:
            raise ValueError("cmd khong phai su kien: 0x%02X" % cmd)
        done = threading.Event()
        with self._lock:
            self._queue.append((cmd, arg, done))
        return done

    def status(self):
        """Khung MISO hop le gan nhat (dict) hoac None."""
        with self._lock:
            return dict(self._status) if self._status else None

    def sync_seq(self, frames=3):
        """Doc ACK_SEQ hien tai cua STM32 de tiep tuc SEQ sau khi Jetson khoi dong lai.
        Neu khong lam, SEQ moi co the trung SEQ cu va bi STM32 coi la lenh gui lai."""
        ack = None
        for _ in range(frames):
            st = self._xfer_parse(build_mosi(CMD_HEARTBEAT, PRESENCE_NONE, self._seq))
            if st is not None:
                ack = st["ack_seq"]
            time.sleep(self._period)
        if ack is not None:
            self._seq = ack
        return ack

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="spi_link")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def close(self):
        self.stop()
        self._spi.close()

    # ---------- Vong lap 15 Hz ----------
    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.step()
            next_t += self._period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -self._period:
                next_t = time.monotonic()      # bi tre qua 1 khung: dong bo lai, khong don khung

    def step(self):
        """Mot khung truyen. Tach rieng de thu duoc ma khong can thread."""
        kind, frame = self._select_frame()
        st = self._xfer_parse(frame)
        self._after_frame(kind, st)

    def _select_frame(self):
        with self._lock:
            if self._current is None and self._queue:
                cmd, arg, done = self._queue.popleft()
                self._seq = (self._seq + 1) & 0xFF
                self._current = _PendingEvent(cmd, arg, self._seq, done)
            cur = self._current
            presence = self._presence
            seq = self._seq
        if cur is None:
            return "hb", build_mosi(CMD_HEARTBEAT, presence, seq)
        if cur.awaiting_check:
            return "check", build_mosi(CMD_HEARTBEAT, presence, seq)
        return "event", build_mosi(cur.cmd, cur.arg, cur.seq)

    def _xfer_parse(self, frame):
        rx = self._spi.xfer2(list(frame))
        self.stats["frames"] += 1
        st = parse_miso(rx)
        if st is None:
            self.stats["miso_bad"] += 1
        else:
            with self._lock:
                self._status = st
        return st

    def _after_frame(self, kind, st):
        with self._lock:
            cur = self._current
            if cur is None:
                return
            if kind == "event":
                cur.attempts += 1
                if cur.attempts > 1:
                    self.stats["event_retx"] += 1
                cur.awaiting_check = True
            elif kind == "check":
                if st is not None and st["ack_seq"] == cur.seq:
                    cur.done.set()
                    self._current = None
                    self.stats["events_acked"] += 1
                else:
                    cur.awaiting_check = False     # chua ACK -> gui lai o khung ke tiep
                    if cur.attempts % WARN_EVERY_ATTEMPTS == 0:
                        print("[SPI] Canh bao: su kien 0x%02X SEQ=%d chua duoc ACK sau %d lan gui"
                              % (cur.cmd, cur.seq, cur.attempts))
