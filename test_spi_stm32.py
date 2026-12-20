# -*- coding: utf-8 -*-
"""
test_spi_stm32.py - Kiem thu tung tang giua Jetson va STM32 that.
Chay:  sudo python3 test_spi_stm32.py <lenh> [tham so]

  hb [giay]      Gui Heartbeat 15 Hz, in trang thai moi giay (mac dinh 10 s)
  fall [so_nguoi] Gui FALL_CONFIRMED (mac dinh 1 nguoi), cho ACK
  up             Gui PERSON_UP, cho ACK
  raw            Gui 1 Heartbeat va in 6 byte tho nhan ve (de soi loi day noi)
  selftest       Gui SELFTEST (demo STM32: dao trang thai LED tren board), cho ACK
  badcrc         Gui khung sai CRC roi 1 Heartbeat: ACK_SEQ KHONG duoc doi
  trunc          Gui khung cut 3 byte roi khung dung: khung dung van phai nhan (thu EXTI4)
  dup            Gui cung 1 SELFTEST 2 lan (cung SEQ): LED tren board phai DOI trang thai (dao dung 1 lan)
"""
import sys
import time
from spi_link import (SpiLink, build_mosi, parse_miso, crc8, open_spidev,
                      CMD_HEARTBEAT, CMD_FALL_CONFIRMED, CMD_PERSON_UP, CMD_SELFTEST)

FRAME_GAP_S = 1.0 / 15


def open_raw():
    return open_spidev(0, 0)


def raw_xfer(spi, frame):
    rx = spi.xfer2(list(frame))
    time.sleep(FRAME_GAP_S)
    return rx, parse_miso(rx)


def run_event(cmd, arg):
    link = SpiLink()
    ack = link.sync_seq()
    print("ACK_SEQ ban dau cua STM32:", ack)
    link.start()
    t0 = time.time()
    done = link.send_event(cmd, arg)
    ok = done.wait(2.0)
    print("Su kien 0x%02X: %s sau %.0f ms, so lan gui lai = %d"
          % (cmd, "DA ACK" if ok else "KHONG ACK", (time.time() - t0) * 1000, link.stats["event_retx"]))
    print("Trang thai STM32:", link.status())
    link.close()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]

    if cmd == "hb":
        secs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        link = SpiLink()
        link.sync_seq()
        link.set_presence(1)
        link.start()
        for _ in range(secs):
            time.sleep(1.0)
            print("frames=%d miso_bad=%d status=%s" % (link.stats["frames"], link.stats["miso_bad"], link.status()))
        link.close()
    elif cmd == "raw":
        spi = open_raw()
        for i in range(3):
            rx, st = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
            print("Lan %d: 6 byte nhan ve = %s -> %s" % (i + 1, " ".join("%02X" % b for b in rx),
                  "KHUNG HOP LE" if st else "khong hop le"))
        print("Mong doi dau khung la 5A va cuoi la A5. Toan 00 hoac toan FF = STM32 khong tra loi.")
        spi.close()
    elif cmd == "fall":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        run_event(CMD_FALL_CONFIRMED, n)
    elif cmd == "up":
        run_event(CMD_PERSON_UP, 0)
    elif cmd == "selftest":
        run_event(CMD_SELFTEST, 0)
    elif cmd == "badcrc":
        spi = open_raw()
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        ack0 = st0["ack_seq"] if st0 else None
        bad = build_mosi(CMD_FALL_CONFIRMED, 1, (ack0 or 0) + 1)
        bad[4] ^= 0x01                                    # lat 1 bit CRC
        raw_xfer(spi, bad)
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, (ack0 or 0) + 1))
        print("ACK_SEQ truoc:", ack0, " sau khung sai CRC:", st1["ack_seq"] if st1 else None)
        print("DAT" if st1 and st1["ack_seq"] == ack0 else "KHONG DAT")
        spi.close()
    elif cmd == "trunc":
        spi = open_raw()
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        ack0 = st0["ack_seq"] if st0 else 0
        seq = (ack0 + 1) & 0xFF
        good = build_mosi(CMD_FALL_CONFIRMED, 1, seq)
        spi.xfer2(good[:3])                               # khung cut: chi 3 byte
        time.sleep(FRAME_GAP_S)
        raw_xfer(spi, good)                               # khung dung ngay sau do
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, seq))
        print("SEQ gui:", seq, " ACK_SEQ doc lai:", st1["ack_seq"] if st1 else None)
        print("DAT" if st1 and st1["ack_seq"] == seq else "KHONG DAT")
        spi.close()
    elif cmd == "dup":
        spi = open_raw()
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        seq = ((st0["ack_seq"] if st0 else 0) + 1) & 0xFF
        for _ in range(2):
            raw_xfer(spi, build_mosi(CMD_SELFTEST, 0, seq))
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, seq))
        print("Da gui SELFTEST SEQ=%d 2 lan; ACK_SEQ=%s. LED tren board phai DOI trang thai so voi truoc khi chay (dao 1 lan). Neu LED khong doi = STM32 xu ly 2 lan = LOI." % (seq, st1["ack_seq"] if st1 else None))
        spi.close()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
