# coding: utf-8 
"""

TỔNG QUAN FILE spi_link.py
Vai trò: Chạy trên Jetson Nano (SPI Master) để giao tiếp 2 chiều với
STM32F103 (SPI Slave) thông qua 4 dây SPI, khung dữ liệu 6 byte có CRC-8.

Luồng hoạt động chính:
1. Chương trình AI (chạy ở luồng chính) chỉ gọi các hàm API:
   - set_presence(v): cập nhật trạng thái có người hay không.
   - send_event(cmd, arg): bỏ sự kiện quan trọng (Ngã, Đứng dậy...) vào hàng đợi.
   - status(): đọc trạng thái mới nhất từ STM32 (SIM, SMS, cờ lỗi...).
2. Một luồng (Thread) chạy ngầm đều đặn 15 lần/giây (15 Hz):
   - Lấy sự kiện từ hàng đợi (nếu có), nếu không thì gửi Heartbeat bình thường.
   - Đóng gói khung 6 byte MOSI -> gửi sang STM32 và đồng thời nhận về 6 byte MISO.
   - Giải mã khung MISO (kiểm tra SOF/EOF và CRC-8).
   - Xử lý cơ chế pipeline 2 nhịp: Gửi sự kiện ở nhịp k -> Nhịp k+1 đọc ACK_SEQ. Nếu khớp thì báo xong; chưa khớp thì nhịp k+2 gửi lại.

"""

import threading  # tạo luồng chạy ngầm (Thread)
import time  # Dùng để canh nhịp thời gian 15 Hz chính xác 
from collections import deque  # Hàng đợi hai đầu (FIFO: vào trước ra trước)

# PHẦN 1: KHAI BÁO HẰNG SỐ 

FRAME_LEN = 6  # Độ dài cố định của mỗi gói tin (cả đi và về) là 6 byte

# Cặp dấu mở đầu (SOF) và kết thúc (EOF) đặt ngược nhau để dễ phân biệt chiều dữ liệu
SOF_MOSI, EOF_MOSI = 0xA5, 0x5A  # Chiều Jetson -> STM32: bắt đầu bằng 0xA5, kết thúc bằng 0x5A
SOF_MISO, EOF_MISO = 0x5A, 0xA5  # Chiều STM32 -> Jetson: bắt đầu bằng 0x5A, kết thúc bằng 0xA5

# Thông số chuẩn CRC-8/SMBUS
CRC8_POLY, CRC8_INIT = 0x07, 0x00  # XOR 0x07, giá trị khởi tạo 0x00

# Mã lệnh (CMD - byte thứ 2 trong khung MOSI)
CMD_HEARTBEAT = 0x01  # hearbeat gửi liên tục báo Jetson vẫn hdong bình thg
CMD_FALL_CONFIRMED = 0x10  # Sự kiện: Xác nhận có người ngã
CMD_PERSON_UP = 0x11  # Sự kiện: Người đã đứng dậy
CMD_SELFTEST = 0x20  # Sự kiện: Yêu cầu STM32 tự test còi/đèn

# Gom nhóm các lệnh quan trọng (bắt buộc phải có ACK xác nhận từ STM32)
EVENT_CMDS = (CMD_FALL_CONFIRMED, CMD_PERSON_UP, CMD_SELFTEST)

# Giá trị tham số ARG cho lệnh Heartbeat (nếu ko arg lệnh heartbeat nào cx như nhau)
PRESENCE_NONE, PRESENCE_NORMAL, PRESENCE_LYING = (
    0,
    1,
    2,
)  # 0: không người, 1: bình thường, 2: đang nằm

# Tham số thời gian & tốc độ
FRAME_HZ = 15   # 15 khung/giây (khớp với FPS camera) 
SPI_SPEED_HZ = 1000000  # Tốc độ xung nhịp SPI: 1 MHz (tốc độ hay đc sử dụng)
WARN_EVERY_ATTEMPTS = (
    15  # Cứ gửi lại 15 lần (~1 giây) mà không có ACK thì in cảnh báo ra màn hình
)


# PHẦN 2: CÁC HÀM XỬ LÝ KHUNG DỮ LIỆU & PHẦN CỨNG

def crc8(data):
    """
    Tính mã kiểm lỗi CRC-8 (đa thức 0x07, init 0x00).
    Mốc kiểm tra chuẩn: crc8(b'123456789') == 0xF4.
    """
    crc = CRC8_INIT  # Bắt đầu với crc = 0x00
    for b in data:  # Duyệt qua từng byte trong dữ liệu 
        crc ^= b  # Trộn byte dữ liệu vào crc bằng phép XOR
        for _ in range(8):  # Xét lần lượt từng bit trong byte (8 bit)
            if crc & 0x80:  # Kiểm tra bit cao nhất (bên trái cùng) có bằng 1 không
                crc = (
                    (crc << 1) ^ CRC8_POLY
                ) & 0xFF  # Nếu = 1: dịch trái 1 bit, XOR với 0x07, cắt gọn 8 bit
            else:
                crc = (
                    crc << 1
                ) & 0xFF  # Nếu = 0: chỉ dịch trái 1 bit, cắt gọn 8 bit (tránh tràn int trong Python)
    return crc


def build_mosi(cmd, arg, seq):
    """
    Đóng gói khung 6 byte để gửi từ Jetson -> STM32:
    [SOF=0xA5, CMD, ARG, SEQ, CRC, EOF=0x5A]
    """
    # & 0xFF đảm bảo mọi giá trị đều nằm gọn trong 1 byte (0..255)
    body = [SOF_MOSI, cmd & 0xFF, arg & 0xFF, seq & 0xFF]
    # Tính CRC trên 4 byte body, gắn vào vị trí thứ 5, cuối cùng là EOF
    return body + [crc8(body), EOF_MOSI]


def parse_miso(rx):
    """
    Kiểm tra và giải mã khung 6 byte nhận về từ STM32 -> Jetson:
    [SOF=0x5A, STATE, FLAGS, ACK_SEQ, CRC, EOF=0xA5]
    Trả về dictionary chứa thông tin nếu hợp lệ, trả về None nếu khung bị hỏng.
    """
    # 1. Kiểm tra đủ 6 byte chưa
    if rx is None or len(rx) != FRAME_LEN:
        return None
    # 2. Kiểm tra đúng dấu mở đầu (0x5A) và kết thúc (0xA5) không
    if rx[0] != SOF_MISO or rx[5] != EOF_MISO:
        return None
    # 3. Tự tính lại CRC-8 của 4 byte đầu, so sánh với byte thứ 5 (rx[4])
    if crc8(rx[0:4]) != rx[4]:
        return None

    """
    Bit 0 (flags & 0x01) — sim_ok: True nếu module SIM 4G đang hoạt động bình thường, sẵn sàng gửi tin nhắn.

    Bit 1 (flags & 0x02) — sms_busy: True nếu STM32 đang bận gửi tin nhắn SMS.

    Bit 2 (flags & 0x04) — ack_received: True nếu người thân đã nhắn tin "ACK" hoặc gọi nhỡ vào SIM để xác nhận tắt báo động (khác với ACK_SEQ ở byte 4 là xác nhận giữa STM32 và Jetson).

    Bit 3 (flags & 0x08) — fault_hb: True nếu STM32 bị mất nhịp tim Heartbeat từ Jetson quá 1 giây (đèn PC13 trên STM32 đang sáng báo lỗi).

    4 bit cao (flags >> 4) — n_sms_sent: Lưu một số nguyên từ 0 đến 15, cho biết số lượng tin nhắn SMS đã gửi đi
    """
    
    # 4. Tách từng bit trong byte FLAGS (rx[2]) thành các trạng thái dễ đọc
    flags = rx[2]
    return {
        "state": rx[1],  # Trạng thái máy báo động của STM32
        "flags": flags,  # Giá trị gốc byte FLAGS
        "sim_ok": bool(flags & 0x01),  # Bit 0: Module SIM 4G sẵn sàng
        "sms_busy": bool(flags & 0x02),  # Bit 1: Đang bận gửi tin nhắn SMS
        "ack_received": bool(
            flags & 0x04
        ),  # Bit 2: Đã nhận được xác nhận từ người thân
        "fault_hb": bool(
            flags & 0x08
        ),  # Bit 3: Cờ báo lỗi mất Heartbeat từ Jetson (> 1 giây)
        "n_sms_sent": flags
        >> 4,  # 4 bit cao: Số lượng tin nhắn SMS đã gửi (dịch phải 4 bit)
        "ack_seq": rx[3],  # Byte thứ 4: Số thứ tự sự kiện gần nhất mà STM32 đã nhận được
    }

def open_spidev(bus=0, dev=0, speed_hz=SPI_SPEED_HZ):
    """
    Mở cổng phần cứng /dev/spidev0.0, cấu hình Mode 0 và tốc độ 1 MHz.
    """
    try:
        # Ưu tiên dùng thư viện spidev chuẩn nếu Jetson đã cài
        import spidev

        spi = spidev.SpiDev()
    except ImportError:
        # Nếu chưa cài, dùng file spi_dev.py tự viết trong cùng thư mục
        from spi_dev import SpiDev

        spi = SpiDev()

    spi.open(bus, dev)  # Mở thiết bị /dev/spidev{bus}.{dev}
    spi.max_speed_hz = speed_hz  # Đặt tốc độ xung nhịp (1 MHz)
    spi.mode = 0b00  # Đặt SPI Mode 0 (CPOL=0, CPHA=0) khớp với phía STM32
    return spi


# PHẦN 3: CLASS ĐẠI DIỆN CHO MỘT SỰ KIỆN ĐANG CHỜ GỬI & XÁC NHẬN
 
class _PendingEvent(object):
    def __init__(self, cmd, arg, seq, done):
        self.cmd = cmd  # Mã lệnh sự kiện (VD: 0x10 - FALL_CONFIRMED)
        self.arg = arg  # Tham số đi kèm (1..15)
        self.seq = seq  # Số thứ tự gắn cho sự kiện này (1..255)
        self.done = (
            done  # Đối tượng threading.Event dùng để báo ngược lại cho AI khi đã có ACK
        )
        self.attempts = 0  # Đếm số lần đã gửi sự kiện này
        self.awaiting_check = False  # Cờ điều khiển pipeline 2 nhịp:
        #   False -> khung tiếp theo sẽ gửi sự kiện này ("event")
        #   True  -> khung tiếp theo sẽ gửi Heartbeat để đọc ACK ("check")


# PHẦN 4: LỚP CHÍNH SpiLink (QUẢN LÝ TOÀN BỘ GIAO TIẾP SPI)

class SpiLink(object):
    def __init__(
        self, spi=None, bus=0, dev=0, speed_hz=SPI_SPEED_HZ, frame_hz=FRAME_HZ
    ):
        # Nếu người gọi không truyền sẵn đối tượng spi giả lập (để test), tự mở phần cứng thật
        if spi is None:
            spi = open_spidev(bus, dev, speed_hz)
        self._spi = spi
        self._period = 1.0 / frame_hz  # Chu kỳ mỗi khung: 1 / 15 ≈ 0.0667 giây
        self._lock = (
            threading.Lock()
        )  # Khóa bảo vệ dữ liệu dùng chung giữa luồng AI và luồng SPI
        self._queue = deque()  # Hàng đợi chứa các sự kiện AI muốn gửi
        self._current = None  # Sự kiện hiện tại đang được xử lý (chưa nhận ACK)
        self._presence = PRESENCE_NONE  # Tham số ARG mặc định của Heartbeat
        self._seq = 0  # Bộ đếm số thứ tự sự kiện (tăng dần từ 0 -> 255 -> 0)
        self._status = None  # Lưu khung MISO hợp lệ gần nhất nhận từ STM32
        self._stop = threading.Event()  # Cờ tín hiệu để yêu cầu dừng luồng nền
        self._thread = None  # Đối tượng luồng nền (spi_link)
        # Bộ đếm thống kê để debug / theo dõi hiệu năng
        self.stats = {"frames": 0, "miso_bad": 0, "event_retx": 0, "events_acked": 0}

    # ---------- NHÓM HÀM API (CHƯƠNG TRÌNH AI SẼ GỌI) ----------
    def set_presence(self, value):
        """AI gọi hàm này để báo tình hình người trong khung hình (0, 1 hoặc 2)."""
        with (
            self._lock
        ):  # Khóa lại để tránh xung đột khi luồng SPI đang đọc biến này
            self._presence = value

    def send_event(self, cmd, arg=0):
        """
        AI gọi hàm này để gửi sự kiện quan trọng.
        Trả về một đối tượng threading.Event (done): AI có thể gọi done.is_set()
        hoặc done.wait() để biết STM32 đã xác nhận hay chưa.
        """
        if cmd not in EVENT_CMDS:
            raise ValueError("cmd khong phai su kien: 0x%02X" % cmd)
        done = threading.Event()
        with self._lock:
            self._queue.append((cmd, arg, done))  # Đưa sự kiện vào cuối hàng đợi
        return done

    def status(self):
        """Trả về bản sao (dict) của khung MISO hợp lệ gần nhất, hoặc None nếu chưa có."""
        with self._lock:
            return dict(self._status) if self._status else None

    def sync_seq(self, frames=3):
        """
        Đồng bộ số thứ tự SEQ với STM32 khi Jetson mới khởi động lại.
        Lý do: Nếu Jetson reset về SEQ=0 trong khi STM32 đang nhớ SEQ=5, các tin mới
        (1, 2, 3, 4, 5) có thể bị STM32 hiểu nhầm là tin cũ và bỏ qua.
        Hàm này gửi vài khung Heartbeat để đọc ACK_SEQ hiện tại từ STM32 rồi đếm tiếp từ đó.
        """
        ack = None
        for _ in range(frames):
            st = self._xfer_parse(
                build_mosi(CMD_HEARTBEAT, PRESENCE_NONE, self._seq)
            )
            if st is not None:
                ack = st["ack_seq"]
            time.sleep(self._period)
        if ack is not None:
            self._seq = ack  # Cập nhật bộ đếm SEQ của Jetson theo STM32
        return ack

    def start(self):
        """Bật luồng chạy ngầm (gửi nhận SPI 15 Hz)."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="spi_link")
        self._thread.daemon = True  # Tự động tắt luồng này khi chương trình chính thoát
        self._thread.start()

    def stop(self):
        """Ra lệnh dừng luồng chạy ngầm và chờ tối đa 2 giây cho luồng kết thúc hẳn."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def close(self):
        """Dừng luồng và đóng cổng /dev/spidev."""
        self.stop()
        self._spi.close()

    # ---------- VÒNG LẶP NỀN 15 HZ ----------
    def _run(self):
        """Vòng lặp chạy liên tục trong luồng nền để giữ nhịp 15 lần/giây ổn định."""
        next_t = time.monotonic()  # Lấy mốc thời gian đơn điệu (không bị ảnh hưởng khi đổi giờ hệ thống)
        while not self._stop.is_set():
            self.step()  # Thực hiện 1 chu kỳ gửi - nhận
            next_t += self._period  # Cộng thêm 66,7 ms để tính mốc thời gian chạy lần kế tiếp
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)  # Nếu làm xong sớm -> ngủ phần thời gian còn lại
            elif delay < -self._period:
                # Nếu vì lý do gì đó bị trễ quá 1 chu kỳ -> reset lại mốc thời gian,
                # tránh tình trạng gửi dồn dập nhiều khung liên tiếp để "bù giờ"
                next_t = time.monotonic()

    def step(self):
        """
        Thực hiện trọn vẹn 1 khung truyền (tách riêng hàm này để dễ chạy unit test mà không cần thread):
        1. Chọn khung cần gửi -> 2. Gửi/nhận qua SPI & giải mã -> 3. Cập nhật trạng thái ACK/retry.
        """
        kind, frame = self._select_frame()
        st = self._xfer_parse(frame)
        self._after_frame(kind, st)

    def _select_frame(self):
        """Quyết định loại khung gửi đi ở nhịp hiện tại: 'hb', 'event' hay 'check'."""
        with self._lock:
            # Nếu không có sự kiện nào đang xử lý dở VÀ hàng đợi có sự kiện mới -> lấy ra
            if self._current is None and self._queue:
                cmd, arg, done = self._queue.popleft()
                self._seq = (
                    self._seq + 1
                ) & 0xFF  # Tăng SEQ lên 1 (nếu quá 255 tự quay về 0)
                self._current = _PendingEvent(cmd, arg, self._seq, done)
            cur = self._current
            presence = self._presence
            seq = self._seq

        if cur is None:
            # Không có sự kiện -> gửi Heartbeat bình thường
            return "hb", build_mosi(CMD_HEARTBEAT, presence, seq)
        if cur.awaiting_check:
            # Nhịp k vừa gửi sự kiện -> nhịp k+1 gửi Heartbeat làm "mồi" xung nhịp để đọc ACK
            return "check", build_mosi(CMD_HEARTBEAT, presence, seq)
        # Có sự kiện và chưa chờ check -> gửi sự kiện đi
        return "event", build_mosi(cur.cmd, cur.arg, cur.seq)

    def _xfer_parse(self, frame):
        """Đẩy 6 byte MOSI ra dây SPI, đồng thời nhận về 6 byte MISO và giải mã."""
        rx = self._spi.xfer2(
            list(frame)
        )  # Giao dịch song công 6 byte (giữ chân CS ở mức thấp suốt 6 byte)
        self.stats["frames"] += 1
        st = parse_miso(rx)
        if st is None:
            self.stats["miso_bad"] += 1  # Khung nhận về sai SOF/EOF hoặc lỗi CRC
        else:
            with self._lock:
                self._status = st  # Cập nhật trạng thái mới nhất cho AI đọc
        return st

    def _after_frame(self, kind, st):
        """Cập nhật trạng thái của sự kiện hiện tại sau khi đã gửi/nhận xong 1 khung."""
        with self._lock:
            cur = self._current
            if cur is None:
                return  # Đang ở chế độ Heartbeat bình thường, không cần làm gì thêm

            if kind == "event":
                # Vừa gửi sự kiện ở nhịp k xong
                cur.attempts += 1
                if cur.attempts > 1:
                    self.stats["event_retx"] += 1  # Đếm số lần phải gửi lại (retransmit)
                cur.awaiting_check = True  # Đánh dấu nhịp k+1 sẽ là nhịp kiểm tra ACK

            elif kind == "check":
                # Đang ở nhịp k+1: kiểm tra xem STM32 đã trả về ACK_SEQ khớp với SEQ của sự kiện chưa
                if st is not None and st["ack_seq"] == cur.seq:
                    cur.done.set()  # Báo cho luồng AI biết "đã gửi thành công"
                    self._current = (
                        None  # Giải phóng để nhịp sau lấy sự kiện tiếp theo trong hàng đợi
                    )
                    self.stats["events_acked"] += 1
                else:
                    # Chưa nhận được ACK (hoặc khung MISO bị hỏng CRC):
                    cur.awaiting_check = False  # Quay lại trạng thái để nhịp k+2 gửi lại sự kiện
                    if cur.attempts % WARN_EVERY_ATTEMPTS == 0:
                        print(
                            "[SPI] Canh bao: su kien 0x%02X SEQ=%d chua duoc ACK sau %d lan gui"
                            % (cur.cmd, cur.seq, cur.attempts)
                        )