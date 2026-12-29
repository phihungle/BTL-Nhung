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


# ---------- CÁC HÀM HỖ TRỢ DÙNG CHUNG ----------


def open_raw():
    """Mở thẳng cổng phần cứng /dev/spidev0.0 để gửi từng gói tin."""
    return open_spidev(0, 0)


def raw_xfer(spi, frame):
    """Gửi đi 1 khung 6 byte thô, chờ 1 khoảng để STM32 kịp xử lý, rồi giải mã gói MISO."""
    rx = spi.xfer2(list(frame))  # Đẩy 6 byte MOSI và nhận về 6 byte MISO
    time.sleep(FRAME_GAP_S)  # Nghỉ giữa 2 khung để không dội tin quá nhanh
    return rx, parse_miso(
        rx
    )  # Trả về cả mảng byte gốc (rx) lẫn kết quả đã giải mã (dict hoặc None)


def run_event(cmd, arg):
    """Hàm dùng chung để test các sự kiện quan trọng (fall, up, selftest) qua class SpiLink."""
    link = SpiLink()
    ack = link.sync_seq()  # Bước 1: Đồng bộ số thứ tự SEQ ban đầu với STM32
    print("ACK_SEQ ban dau cua STM32:", ack)

    link.start()  # Bước 2: Bật luồng gửi nhận SPI 
    t0 = time.time()  # Ghi lại mốc thời gian bắt đầu gửi để đo độ trễ phản hồi
    done = link.send_event(cmd, arg)  # Đưa sự kiện vào hàng đợi

    # Chờ tối đa 2 giây xem STM32 có trả về ACK_SEQ khớp hay không (done.set())
    ok = done.wait(2.0)

    # In kết quả: thành công hay thất bại, mất bao nhiêu ms, và phải gửi lại (retransmit) mấy lần
    print(
        "Su kien 0x%02X: %s sau %.0f ms, so lan gui lai = %d"
        % (
            cmd,
            "DA ACK" if ok else "KHONG ACK",
            (time.time() - t0) * 1000,
            link.stats["event_retx"],
        )
    )
    print("Trang thai STM32:", link.status())
    link.close()  # Bước 3: Dừng luồng ngầm và đóng cổng SPI an toàn


# ---------- HÀM CHÍNH: ĐỌC THAM SỐ TỪ TERMINAL ĐỂ CHỌN BÀI TEST ----------


def main():
    # sys.argv là danh sách các chữ người dùng gõ trên Terminal.
    # Ví dụ gõ: "python3 test_spi.py fall 2" -> sys.argv = ["test_spi.py", "fall", "2"]
    # Nếu không gõ tên bài test (len < 2), in hướng dẫn sử dụng (__doc__) rồi thoát.
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]  # Lấy tên bài test ở vị trí thứ 1

    # 1. Bài test Heartbeat: gửi heartbeat 15 Hz liên tục trong N giây (mặc định 10 giây)
    if cmd == "hb":
        secs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        link = SpiLink()
        link.sync_seq()
        link.set_presence(1)  # Giả lập đang có 1 người trong khung hình
        link.start()
        for _ in range(secs):
            time.sleep(1.0)
            # Cứ mỗi giây in ra: tổng số khung đã gửi, số khung MISO bị lỗi, và trạng thái mới nhất của STM32
            print(
                "frames=%d miso_bad=%d status=%s"
                % (
                    link.stats["frames"],
                    link.stats["miso_bad"],
                    link.status(),
                )
            )
        link.close()

    # 2. Bài test Raw: soi trực tiếp 6 byte hex STM32 trả về để bắt bệnh đường dây
    elif cmd == "raw":
        spi = open_raw()
        for i in range(3):
            rx, st = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
            print(
                "Lan %d: 6 byte nhan ve = %s -> %s"
                % (
                    i + 1,
                    " ".join("%02X" % b for b in rx),
                    "KHUNG HOP LE" if st else "khong hop le",
                )
            )
        # Nếu toàn 00 (mất kết nối/kéo xuống mass) hoặc toàn FF (hở mạch/kéo lên nguồn) -> STM32 chưa phản hồi
        print(
            "Mong doi dau khung la 5A va cuoi la A5. Toan 00 hoac toan FF = STM32 khong tra loi."
        )
        spi.close()

    # 3. Bài test báo ngã (mặc định arg = 1 nếu không truyền tham số thứ 2)
    elif cmd == "fall":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        run_event(CMD_FALL_CONFIRMED, n)

    # 4. Bài test người đã đứng dậy
    elif cmd == "up":
        run_event(CMD_PERSON_UP, 0)

    # 5. Bài test tự kiểm tra (thường làm đảo trạng thái đèn LED trên board STM32)
    elif cmd == "selftest":
        run_event(CMD_SELFTEST, 0)

    # 6. Bài test cố tình làm SAI MÃ CRC (kiểm tra STM32 có biết loại bỏ gói nhiễu không)
    elif cmd == "badcrc":
        spi = open_raw()
        # Gửi 2 gói Heartbeat để lấy ACK_SEQ hiện tại (ack0) của STM32
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        ack0 = st0["ack_seq"] if st0 else None

        # Tạo gói báo ngã mới rồi cố tình lật 1 bit ở byte thứ 4 (byte CRC) bằng phép XOR (^= 0x01)
        bad = build_mosi(CMD_FALL_CONFIRMED, 1, (ack0 or 0) + 1)
        bad[4] ^= 0x01
        raw_xfer(spi, bad)

        # Gửi Heartbeat đọc lại ACK_SEQ xem có bị thay đổi không
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, (ack0 or 0) + 1))
        print(
            "ACK_SEQ truoc:",
            ack0,
            " sau khung sai CRC:",
            st1["ack_seq"] if st1 else None,
        )
        # DAT nếu ACK_SEQ vẫn giữ nguyên như cũ (chứng tỏ STM32 đã vứt bỏ gói sai CRC)
        print("DAT" if st1 and st1["ack_seq"] == ack0 else "KHONG DAT")
        spi.close()

    # 7. Bài test gửi KHUNG CỤT 3 BYTE (kiểm tra STM32 có bị lệch khung / kẹt không)
    elif cmd == "trunc":
        spi = open_raw()
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        ack0 = st0["ack_seq"] if st0 else 0
        seq = (ack0 + 1) & 0xFF
        good = build_mosi(CMD_FALL_CONFIRMED, 1, seq)

        spi.xfer2(good[:3])  # Cố tình chỉ gửi nửa khung (3 byte đầu)
        time.sleep(FRAME_GAP_S)
        raw_xfer(spi, good)  # Ngay sau đó gửi lại 1 khung chuẩn đủ 6 byte

        # Kiểm tra STM32 có tự đồng bộ lại được và ACK đúng khung chuẩn sau đó không
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, seq))
        print(
            "SEQ gui:", seq, " ACK_SEQ doc lai:", st1["ack_seq"] if st1 else None
        )
        print("DAT" if st1 and st1["ack_seq"] == seq else "KHONG DAT")
        spi.close()

    # 8. Bài test gửi TRÙNG SỐ THỨ TỰ SEQ (kiểm tra chống xử lý đúp khi retransmit)
    elif cmd == "dup":
        spi = open_raw()
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        _, st0 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, 0))
        seq = ((st0["ack_seq"] if st0 else 0) + 1) & 0xFF

        # Cố tình gửi cùng 1 lệnh SELFTEST với cùng 1 số SEQ liên tiếp 2 lần
        for _ in range(2):
            raw_xfer(spi, build_mosi(CMD_SELFTEST, 0, seq))
        _, st1 = raw_xfer(spi, build_mosi(CMD_HEARTBEAT, 1, seq))

        # Nếu STM32 chống trùng tốt: chỉ thực thi 1 lần -> LED đảo trạng thái 1 lần (sáng->tắt hoặc tắt->sáng).
        # Nếu STM32 bị lỗi thực thi 2 lần -> LED đảo 2 lần (quay về trạng thái cũ như chưa bấm).
        print(
            "Da gui SELFTEST SEQ=%d 2 lan; ACK_SEQ=%s. LED tren board phai DOI trang thai so voi truoc khi chay (dao 1 lan). Neu LED khong doi = STM32 xu ly 2 lan = LOI."
            % (seq, st1["ack_seq"] if st1 else None)
        )
        spi.close()

    else:
        # Gõ sai tên bài test -> in lại hướng dẫn sử dụng
        print(__doc__)


# Điểm bắt đầu của chương trình: chỉ gọi main() khi chạy trực tiếp file này bằng python3
if __name__ == "__main__":
    main()