# STM32 Firmware – Hệ thống cảnh báo té ngã

## 1. Cấu trúc và chức năng

```text
STM32_Firmware/
├── README.md
├── Fall_Detection_STM32/
│   ├── Src/              # Mã nguồn C
│   ├── Inc/              # Header
│   ├── Drivers/          # STM32 HAL/CMSIS
│   ├── Startup/          # Khởi động MCU
│   ├── .project, .cproject, .settings/
│   ├── Fall_Detection_STM32.ioc
│   ├── Fall_Detection_STM32 Debug.cfg
│   └── STM32F103C8TX_FLASH.ld
└── docs/                 # Lịch sử thay đổi và kiểm thử
```

| Module | Chức năng |
|---|---|
| main.c | Khởi tạo, vòng lặp chính |
| spi.c | SPI1 Slave, mode 0, NSS phần cứng |
| spi_slave.c | Nhận/trả khung, phục hồi SPI, quản lý ACK, chống lặp sự kiện, theo dõi Heartbeat |
| spi_packet.c | Kiểm tra khung, CRC-8, CMD/ARG, mã hóa phản hồi |
| alert_fsm.c | Máy trạng thái, LED, còi Active và lịch yêu cầu SMS |
| app_time.c | TIM2 tick 1 ms, debounce nút 20 ms, watchdog |
| sms_port.c | Adapter SIM offline, chờ tích hợp driver thật |
| gpio.c | Khởi tạo GPIO |
| stm32f1xx_it.c | Điều phối ngắt |
| Drivers/, Startup/ | HAL/CMSIS, mã khởi động, thành phần hỗ trợ của ST |

Luồng: Jetson → SPI Slave → kiểm tra packet/CRC → Alert FSM → LED/còi và giao diện SMS. Nút PB1 đi qua app_time đến FSM; trạng thái/FLAGS/ACK_SEQ được trả về Jetson.

## 2. Kết nối phần cứng

| Jetson Nano (chân vật lý) | STM32 | Tín hiệu |
|---|---|---|
| 19 | PA7 | MOSI |
| 21 | PA6 | MISO |
| 23 | PA5 | SCK |
| 24 | PA4 | CS0/NSS |
| 25 | GND | GND chung |

Dùng đúng header và cấu hình SPI của Jetson Nano đã thử nghiệm; đối chiếu pinout nếu đổi board.

| STM32 | Thiết bị |
|---|---|
| PB0 | LED active-high qua điện trở |
| PB1 | Nút nhấn xuống GND, pull-up nội |
| PB6 | Còi Active qua mạch driver phù hợp, active-high |
| PC13 | LED trạng thái/lỗi trên Blue Pill, active-low |

Logic SPI 3,3 V; không đưa tín hiệu 5 V vào GPIO. Không cấp tải còi công suất trực tiếp từ GPIO. Dùng GND chung và nguồn phù hợp, tránh cấp nguồn ngược hoặc nối song song nguồn.

ST-LINK: SWDIO → PA13, SWCLK → PA14, GND → GND; cấp nguồn/VTref theo loại ST-LINK. BOOT0 = 0 để chạy Flash.

## 3. Build và nạp STM32

R4 là gói source-only, không kèm ELF cũ. Khi cập nhật repository, bỏ các file build đã theo dõi trong Fall_Detection_STM32/Debug/ và file Firmware/Fall_Detection_STM32.elf của bản cũ; không nạp nhầm ELF đó. Giữ file .gitignore hiện có. Nếu nhóm muốn phát hành ELF, chỉ dùng ELF R4 vừa build và kiểm thử, ưu tiên file release riêng.

1. Giải nén project.
2. STM32CubeIDE → File → Import → Existing Projects into Workspace → chọn thư mục Fall_Detection_STM32.
3. Chọn cấu hình Debug, Clean và Build.
4. File đầu ra: `Fall_Detection_STM32/Debug/Fall_Detection_STM32.elf`.
5. Không Generate Code từ .ioc cũ vì cấu hình CubeMX chưa đồng bộ đầy đủ với mã hiện tại.

### Nạp bằng OpenOCD trên Windows

Đã nạp bằng ST-LINK V2 clone và OpenOCD đi kèm STM32CubeIDE 2.3.0. Không cần CubeProgrammer nếu kết nối bằng OpenOCD hoạt động.

Mở PowerShell tại **thư mục Fall_Detection_STM32**. Đóng phiên debug khác nếu đang chạy. Điều chỉnh đường dẫn IDE theo máy.

```powershell
$root = "C:\ST\STM32CubeIDE_2.3.0"
$ocd = Get-ChildItem $root -Recurse -Filter openocd.exe | Select-Object -First 1 -ExpandProperty FullName
$cfg = Get-ChildItem $root -Recurse -Filter stlink-dap.cfg | Select-Object -First 1
if (!$ocd -or !$cfg) { throw "OpenOCD or config not found" }
$scripts = $cfg.Directory.Parent.FullName
$projectCfg = Join-Path (Get-Location).Path "Fall_Detection_STM32 Debug.cfg"
$elf = Join-Path (Get-Location).Path "Debug\Fall_Detection_STM32.elf"
if (!(Test-Path $projectCfg) -or !(Test-Path $elf)) { throw "Missing config or ELF. Build first." }
$elf = $elf.Replace('\','/')
& $ocd -s "$scripts" -f "$projectCfg" -c "reset_config none" -c "adapter speed 100" -c "init" -c "halt" -c "program {$elf} verify reset exit"
```

Kết quả mong đợi: Programming Finished, Verified OK, Resetting Target. Nếu không Verified OK, kiểm tra nguồn/SWD/GND và kết nối lại, không coi là đã nạp thành công. Cảnh báo reset chỉ Cortex-M có thể xuất hiện; nếu ngoại vi không khởi động đúng, dừng Master gửi SPI và reset STM32 bằng nút reset hoặc cấp nguồn lại an toàn. 

## 4. Cấu hình Jetson và khắc phục lỗi sau reboot

Môi trường kiểm thử: Jetson Nano Ubuntu 18.04, bộ script của B nằm ở `~/spi_pkg/jetson`. Dùng SPI bus 0, device 0, mode 0, 8 bit, MSB first, tốc độ mục tiêu 1 MHz, Heartbeat 15 Hz.

Trên đúng Jetson Nano đã kiểm thử, sau khi khởi động lại, lần gửi đầu tiên không nhận được khung MISO hợp lệ và báo không ACK sau 2000 ms (14 lần gửi lại). Kiểm tra thanh ghi bằng:

```bash
sudo busybox devmem 0x6000d008 8
```

Giá trị quan sát được là `0x1F`. Trên chính cấu hình Jetson này, thao tác đã dùng để phục hồi SPI là:

```bash
sudo busybox devmem 0x6000d008 8 0x00
```

Sau đó FALL nhận ACK, STM32 chuyển ALERT và còi kêu. Khi kiểm thử lại trên mạch nhóm ngày 18/12, trước khi ghi thanh ghi có 154/154 khung MISO lỗi; sau khi ghi có 0/154 khung lỗi, trạng thái IDLE và Heartbeat hợp lệ. Đây là cách xử lý tạm đã xác nhận trên board đang thử nghiệm, không phải cấu hình lưu vĩnh viễn; cần kiểm tra lại sau reboot. Chỉ dùng lệnh ghi trực tiếp thanh ghi khi đúng phần cứng/cấu hình đã xác nhận và Master đang dừng; không áp dụng mù quáng cho model Jetson khác hoặc giá trị thanh ghi khác. Giải pháp dài hạn: thành viên B xác định cấu hình pinmux/GPIO phù hợp ngay khi khởi động, tránh phụ thuộc lệnh devmem thủ công.

## 5. Giao thức SPI

Full duplex, CS active-low, 6 byte liên tục mỗi khung, Master nhả CS giữa các khung.

```text
MOSI: A5 CMD   ARG   SEQ     CRC 5A
MISO: 5A STATE FLAGS ACK_SEQ CRC A5
```

CRC-8: poly 0x07, init 0x00, xorout 0x00, không phản chiếu, tính trên 4 byte đầu. ACK cập nhật sau khi xử lý sự kiện và được đọc ở khung tiếp theo. Master kiểm tra SOF, EOF và CRC trước khi dùng ACK. ACK_SEQ theo R3/R4 là SEQ của sự kiện hợp lệ gần nhất, không phải SEQ của Heartbeat. Master đồng bộ ACK_SEQ ban đầu, tăng SEQ cho sự kiện mới và giữ nguyên SEQ khi gửi lại.

| CMD hex | ARG | Chức năng |
|---|---|---|
| 01 | 0–2 | HEARTBEAT |
| 10 | 1–15 | FALL_CONFIRMED |
| 11 | 0 | PERSON_UP |
| 20 | 0 | SELFTEST |

STATE: 0 IDLE; 1 ALERT; 2 SENDING; 3 WAIT_ACK; 4 RECOVERY; 5 EXHAUSTED.

FLAGS: bit 0 SIM_OK; bit 1 SMS_BUSY; bit 2 ACK_RECEIVED (hủy cảnh báo); bit 3 FAULT_HB; bit 4–7 số SMS cảnh báo đã xác nhận gửi.

Sau 1000 ms không nhận khung hợp lệ, firmware nhận biết mất liên lạc. PC13 báo lỗi; khi nhận lại khung hợp lệ, FAULT_HB được đưa vào phản hồi, sau đó xóa khi liên lạc ổn định. PC13 còn nháy khi SIM offline.

## 6. Nội dung sửa R4

So với firmware đã đưa lên GitHub trước đây: chỉ thay đổi file nguồn `Fall_Detection_STM32/Src/spi_slave.c`. Các file mã nguồn còn lại, header, thư viện HAL/CMSIS, project CubeIDE, GPIO, FSM và giao diện SIM không thay đổi.

Các thay đổi tích lũy từ bản GitHub cũ đến R4:
- PA4 NSS dùng pull-up nội, EXTI4 được đặt mức ưu tiên 0, xóa pending IRQ khi khởi tạo.
- Khung thiếu/thừa byte bị loại và SPI được rearm; kiểm soát truy cập thanh ghi/các biến nhận khi kết thúc khung và khi ngắt.
- Dùng thanh ghi SPI DR theo kiểu truy cập CMSIS thay vì ép con trỏ byte.
- ACK_SEQ chỉ cập nhật theo sự kiện hợp lệ; không bị Heartbeat ghi đè và không xóa lịch sử sự kiện khi mất Heartbeat.
- Cơ chế dự phòng khoảng trống nhận 3 tick (~3 ms) khi NSS không nhả đúng (chi tiết dưới đây).

Trước R4, sau khi truyền khung cắt còn 3 byte, phản hồi tiếp theo từng bị lệch (nhận đuôi phản hồi trước); phải retry mới nhận được sự kiện. Đọc GPIOA_IDR cũng từng thấy PA4 thấp. Chưa khẳng định nguyên nhân vật lý do driver Jetson hay đường CS.

R4 bổ sung cơ chế nhận biết khoảng trống RX khoảng 3 ms bằng tick TIM2, làm ranh giới khung dự phòng khi NSS chưa nhả. Khung thiếu/thừa byte bị loại, SPI1 được reset/rearm, không cập nhật ACK_SEQ. Khung đủ vẫn phải qua bộ kiểm tra CRC. Không đổi format, CMD/ARG, FSM, pin, cơ chế ACK R3 hoặc adapter SMS; chỉ sửa spi_slave.c trong các file nguồn firmware.

Thiết kế dựa trên burst 6 byte liên tục và khoảng cách khung ~67 ms. Khoảng nghỉ dài giữa các byte có thể bị xem là hết khung. NSS rising vẫn là ranh giới chính; workaround không thay thế việc cấu hình CS đúng. Xem docs/SPI_Recovery_R4.md để đọc phân tích và kết quả test giả lập trước khi chạy board.

## 7. Chạy kiểm thử trên Jetson

```bash
cd ~/spi_pkg/jetson
sudo python3 test_spi_stm32.py --help
sudo python3 test_spi_stm32.py hb 10
sudo python3 test_spi_stm32.py fall
sudo python3 test_spi_stm32.py up
sudo python3 test_spi_stm32.py badcrc
sudo python3 test_spi_stm32.py trunc
sudo python3 test_spi_stm32.py up
sudo python3 test_spi_stm32.py dup
```

Chỉ dùng một Master tại một thời điểm; đây là các lệnh mô phỏng sự kiện kiểm thử, không chạy đồng thời với ứng dụng AI. Các bài FALL/TRUNC có thể kích hoạt còi. Kết thúc bằng UP để về IDLE.

### Kết quả phần cứng R4

| Kiểm thử | Kết quả ghi nhận |
|---|---|
| Nạp OpenOCD | Verified OK |
| FALL | ACK sau 133 ms, retry = 0, state = 1; còi kêu (người thử xác nhận) |
| UP | ACK sau 135 ms, retry = 0, state = 0 |
| TRUNC | Lần đầu SEQ 3 khớp ACK 3; 5 vòng lặp tiếp SEQ 5, 7, 9, 11, 13 đều báo DAT |
| UP trong 5 vòng lặp | 136, 132, 132, 137, 137 ms; retry = 0 |
| CRC sai | ACK_SEQ giữ nguyên 14, script báo DAT |
| Duplicate SELFTEST | Gửi 2 lần SEQ 15, ACK_SEQ = 15; chưa xác nhận độc lập số lần kích hoạt LED/còi |
| Heartbeat 10 s | frames = 154, miso_bad = 0, fault_hb = False, ACK_SEQ giữ nguyên |
| Ngừng Heartbeat 3 s | Khi khôi phục: FLAGS 0 → 8 → 0; fault_hb False → True → False; ACK_SEQ giữ nguyên 15 |
| Button PB1 | FALL SEQ 3, ACK sau 132 ms; sau nhấn nút state = 0, FLAGS = 4, ACK_RECEIVED = True, ACK_SEQ = 3. Heartbeat 20 s: 304 khung, 0 lỗi MISO |
| Cảnh báo lại sau hủy | FALL SEQ 4: ACK 135 ms, state = 1, ACK_RECEIVED = False; UP SEQ 5: ACK 135 ms, state = 0; cả hai retry = 0 |
| Duplicate FALL sau hủy | FALL SEQ 6: state = 1; nhấn nút: state = 0, FLAGS = 4, ACK_RECEIVED = True. Gửi lại đúng FALL SEQ 6: 5 phản hồi tiếp theo vẫn state = 0, FLAGS = 4, ACK_SEQ = 6; không tái kích hoạt FSM |

Thời gian ACK là số đo từ script Jetson, không phải độ trễ riêng của SPI. Các kết quả trên chứng minh hoạt động trong kịch bản thử nghiệm, không phải chứng nhận độ tin cậy toàn bộ hệ thống.

### Kiểm thử chống trùng FALL trên board

Sau khi đưa STM32 về IDLE, dùng bộ script của B trên Jetson để gửi FALL với SEQ mới, duy trì Heartbeat rồi nhấn nút hủy trong khoảng 10 giây. Sau đó gửi lại nguyên khung FALL đó (không tăng SEQ). Đọc các phản hồi tiếp theo: yêu cầu state = 0, FLAGS bit 2 = 1 và ACK_SEQ không đổi. Kịch bản này đạt với SEQ 6. Kiểm thử xác nhận không kích hoạt lại FSM khi nhận bản sao của sự kiện cuối cùng; không chứng minh chống mọi gói cũ đến sai thứ tự.

**Lưu ý SELFTEST:** firmware hiện kích LED PB0/còi khoảng 500 ms khi IDLE, không đảo trạng thái LED cố định như mô tả trong lệnh dup của B. Bài chống trùng FALL đã đạt; số lần kích hoạt vật lý trong bài SELFTEST riêng chưa được xác nhận.


