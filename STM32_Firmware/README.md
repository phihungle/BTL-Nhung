STM32 Firmware – Hệ thống cảnh báo té ngã
Phiên bản V5 – cập nhật còi Active theo phần cứng của thành viên D. Thay đổi này cần được đồng bộ vào Full SPEC.

Firmware thành viên C, sử dụng STM32F103C8T6 (Blue Pill) làm SPI Slave nhận sự kiện từ Jetson Nano, điều khiển LED, còi và nút hủy cảnh báo. Giao thức chung xem Full SPEC.
1. Cấu trúc thư mục
```text
STM32_Firmware/
├── README.md
├── Fall_Detection_STM32/       # Project STM32CubeIDE
│   ├── Src/                   # Mã nguồn C
│   ├── Inc/                   # Header
│   ├── Drivers/               # HAL và CMSIS
│   ├── Startup/               # Mã khởi động
│   ├── .project, .cproject     # Cấu hình IDE/build
│   ├── Fall_Detection_STM32.ioc
│   ├── Fall_Detection_STM32 Debug.cfg
│   └── STM32F103C8TX_FLASH.ld
├── Firmware/
│   └── Fall_Detection_STM32.elf # Firmware đã biên dịch
└── docs/                      # Báo cáo MISRA và kiểm thử
```
2. Chức năng từng file/module
File	Chức năng
`main.c` / `main.h`	Điểm vào chương trình, cấu hình clock 72 MHz, khởi tạo module, vòng lặp chính; header định nghĩa chân LED, nút, còi và Error_Handler.
`spi.c` / `spi.h`	Khởi tạo SPI1 Slave, Mode 0, 8 bit, MSB first, NSS phần cứng; cấu hình chân và ngắt SPI.
`spi_slave.c` / `spi_slave.h`	Nhận/trả khung 6 byte qua ngắt SPI1 và EXTI4 (NSS); kiểm tra khung, chống xử lý trùng SEQ, chuyển sự kiện đến FSM, tạo phản hồi, giám sát mất heartbeat và LED lỗi PC13.
`spi_packet.c` / `spi_packet.h`	Tính CRC-8, kiểm tra SOF/EOF, CMD/ARG, giải mã yêu cầu và đóng gói phản hồi.
`alert_fsm.c` / `alert_fsm.h`	Máy trạng thái cảnh báo; điều khiển LED, còi Active bằng GPIO PB6 (bật/tắt theo nhịp đôi), xử lý FALL/UP/CANCEL/SELFTEST và lập lịch yêu cầu SMS.
`app_time.c` / `app_time.h`	TIM2 tick 1 ms, EXTI1 cho nút nhấn, debounce 20 ms, khởi tạo và refresh IWDG khoảng 1 giây (phụ thuộc LSI).
`sms_port.c` / `sms_port.h`	Giao diện kết nối module SIM của thành viên D. V5 vẫn dùng adapter offline, không gửi SMS thật.
`gpio.c` / `gpio.h`	Khởi tạo GPIO cơ bản cho LED, còi, nút; một số chân được cấu hình lại trong module ứng dụng.
`stm32f1xx_it.c` / `stm32f1xx_it.h`	Handler ngắt và ngoại lệ Cortex-M3; chuyển ngắt SPI1/EXTI4 đến module SPI. TIM2/EXTI1 được triển khai trong app_time.c.
`stm32f1xx_hal_msp.c`	Khởi tạo hỗ trợ phần cứng HAL mức thấp.
`stm32f1xx_hal_conf.h`	Cấu hình thư viện HAL.
`system_stm32f1xx.c`	Khởi tạo hệ thống CMSIS và quản lý SystemCoreClock.
`syscalls.c`, `sysmem.c`	Hỗ trợ runtime C/newlib và cấp phát heap.
`Startup/startup_stm32f103c8tx.s`	Vector ngắt, Reset_Handler và khởi động trước main.
`STM32F103C8TX_FLASH.ld`	Linker script bố trí chương trình và dữ liệu trong Flash/RAM.
`Drivers/`	Thư viện STM32 HAL, CMSIS và giấy phép đi kèm; không phải toàn bộ code do thành viên C tự viết.
`.project`, `.cproject`, `.settings/`, `.mxproject`	Metadata và cấu hình project/build CubeIDE.
`.ioc`	Cấu hình CubeMX cũ, chưa đồng bộ đầy đủ với firmware hiện tại. Không Generate Code lại.
`Debug.cfg`, `Debug.launch` (tên đầy đủ có tiền tố Fall_Detection_STM32)	Cấu hình OpenOCD/ST-LINK và phiên debug IDE.
`.gitignore`	Loại trừ file build/tạm khỏi Git; ELF bàn giao được thêm riêng.
`Firmware/Fall_Detection_STM32.elf`	File đã build để nạp trực tiếp vào MCU. Không chạy ELF này như ứng dụng Windows/Linux.
`docs/MISRA_Report_V4_Project.txt`	Kết quả phân tích tĩnh Cppcheck/MISRA của V4 (không áp dụng như kết quả kiểm tra V5).
`docs/MISRA_Review_V4.md`	Giải trình các cảnh báo và giới hạn phân tích.
`docs/Validation_V4.md`	Kết quả và phạm vi kiểm thử V4.
Luồng xử lý: Jetson (Master) → SPI Slave → kiểm tra packet/CRC → Alert FSM → LED/còi và giao diện SMS. Nút nhấn đi qua app_time → FSM. Trạng thái/flags/ACK được trả về Jetson ở khung SPI kế tiếp.
3. Đấu nối phần cứng
SPI và cảnh báo
STM32	Kết nối
PA4	CS/NSS từ Master
PA5	SCK từ Master
PA6	MISO về Master
PA7	MOSI từ Master
GND	GND chung với Master
PB0	LED active-high qua điện trở hạn dòng
PB1	Nút nhấn xuống GND, pull-up nội
PB6	Còi Active qua mạch transistor phù hợp (active-high, đúng điện áp định mức)
PC13	LED lỗi trên Blue Pill, active-low
Dùng logic 3.3 V; xác định chân SPI của Jetson theo model và cấu hình của thành viên B. Không nối tín hiệu 5 V trực tiếp, không cấp còi công suất trực tiếp từ GPIO.
ST-LINK (SWD)

ST-LINK	STM32
SWDIO	PA13/SWDIO
SWCLK	PA14/SWCLK
GND	GND
3.3V/VTref	Theo loại ST-LINK và phương án cấp nguồn
Cấp nguồn đúng cho board; tránh nối song song hai nguồn. VTref trên ST-LINK chính hãng có thể chỉ là chân tham chiếu, không phải đầu cấp nguồn. BOOT0 = 0 để chạy Flash. Kết nối ST-LINK với máy tính qua USB.
4. Tải và nạp firmware bằng terminal (Windows PowerShell)
4.1. Chuẩn bị
Cần Git (hoặc tải ZIP từ nhánh stm32), ST-LINK, driver ST-LINK và OpenOCD. Có thể dùng OpenOCD đi kèm STM32CubeIDE 2.3.0; không cần mở IDE, không cần build lại. Nếu không cài IDE, có thể dùng bản OpenOCD tương thích ST-LINK DAP và cấu hình đi kèm; lệnh tìm đường dẫn bên dưới dành cho bản CubeIDE.
4.2. Tải code
giải nén rồi mở PowerShell tại thư mục STM32_Firmware. Không cần chạy git clone nữa.
4.3. Xác định OpenOCD và ELF
Chạy từ thư mục STM32_Firmware:
```powershell
$root = "C:\ST\STM32CubeIDE_2.3.0"
$ocd = (Get-ChildItem $root -Recurse -Filter openocd.exe | Select-Object -First 1).FullName
$cfg = (Get-ChildItem $root -Recurse -Filter stm32f1x.cfg | Select-Object -First 1).FullName
$scripts = Split-Path (Split-Path $cfg)
$projectCfg = (Resolve-Path ".\Fall_Detection_STM32\Fall_Detection_STM32 Debug.cfg").Path
$elf = (Resolve-Path ".\Firmware\Fall_Detection_STM32.elf").Path
Test-Path $ocd
Test-Path $projectCfg
Test-Path $elf
```
Cả ba kết quả phải là True. Nếu CubeIDE cài nơi khác, sửa `$root` theo máy. Kiểm tra `$scripts` chứa `interface/stlink-dap.cfg` và `target/stm32f1x.cfg`. Nếu file Debug.cfg không có trên GitHub, yêu cầu C bổ sung; không dùng file cấu hình của MCU khác.
4.4. Nạp và chạy
```powershell
& $ocd -s "$scripts" -f "$projectCfg" -c "init" -c "reset halt" -c "mmw 0xE0042004 0x00000300 0x00000000" -c "program {$elf} verify reset exit"
```
Lệnh mmw đặt bit dừng IWDG/WWDG khi core bị halt để tránh watchdog làm gián đoạn quá trình nạp. Đây là trình tự nạp có cấu hình dừng watchdog khi debug; chưa xác nhận lại riêng trình tự này trên V5 hoặc máy Chi.
Kết quả mong đợi:
```text
** Programming Finished **
** Verify Started **
** Verified OK **
** Resetting Target **
```
Sau khi Verified OK, tắt/cấp nguồn lại STM32 an toàn để reset cả ngoại vi (không để Master cấp nguồn ngược qua chân tín hiệu). Firmware tự chạy khi cấp nguồn, không cần giữ terminal hay IDE mở.
Nếu gặp `Verify Failed`, không coi là nạp thành công. Kiểm tra nguồn, dây SWD, GND, đóng phiên debug khác rồi thử lại. Cảnh báo core-only reset có thể xuất hiện với cấu hình hiện tại. Nếu không nhận ST-LINK, kiểm tra driver/cáp. Không cần sửa code chỉ vì lỗi kết nối.
5. Chạy thử chức năng với Jetson
STM32 là Slave, không có giao diện nhập lệnh trực tiếp qua PowerShell. Terminal ở mục 4 chỉ dùng để nạp firmware. Để test sự kiện, Master phải gửi SPI thực. Không gửi lệnh `fall` bằng terminal Windows tới STM32. Dùng chương trình SPI Master của B; ESP32 từng được dùng làm Master giả lập nội bộ, không nằm trong gói bàn giao này.
Giao thức SPI
Mode 0, full duplex, MSB first, 8 bit, mục tiêu 1 MHz và 15 Hz. Giữ CS thấp suốt 6 byte rồi nhả giữa các khung.
```text
Master → STM32: A5 CMD   ARG   SEQ     CRC 5A
STM32 → Master: 5A STATE FLAGS ACK_SEQ CRC A5
```
CRC-8 polynomial 0x07, init 0x00, xorout 0x00, không phản chiếu, tính trên 4 byte đầu. ACK của khung k xuất hiện ở khung k+1. Master kiểm tra header/footer/CRC trước khi đọc ACK. Sự kiện đầu dùng SEQ=1, tăng SEQ cho sự kiện mới, giữ nguyên khi retry; heartbeat giữ SEQ hiện tại.
CMD (hex)	ARG	Chức năng
01	0–2	Heartbeat
10	1–15	FALL_CONFIRMED
11	0	PERSON_UP
20	0	SELFTEST
Ví dụ khung hex hợp lệ: heartbeat ban đầu `A5 01 01 00 CF 5A`; phản hồi IDLE ban đầu `5A 00 00 00 60 A5`; FALL SEQ=1 `A5 10 01 01 01 5A`. Sau FALL, gửi heartbeat với SEQ=1 `A5 01 02 01 F7 5A`, mong đợi phản hồi `5A 01 00 01 0C A5` khi adapter SIM offline và không lỗi heartbeat.
STATE	Ý nghĩa
0	IDLE
1	ALERT
2	SENDING
3	WAIT_ACK
4	RECOVERY
5	EXHAUSTED
FLAGS: bit 0 SIM_OK; bit 1 SMS_BUSY; bit 2 ACK_RECEIVED; bit 3 FAULT_HB; bit 4–7 số SMS báo động đã xác nhận gửi. Khi mất khung hợp lệ từ 1 giây, PC13 báo lỗi; phản hồi sau khung hợp lệ đầu tiên mang FAULT_HB và lịch sử chống trùng được xóa. Reboot Master dưới 1 giây với SEQ trùng chưa được giải quyết.
Checklist kiểm thử
Thao tác	Kết quả mong đợi
Heartbeat liên tục	IDLE, HB_FAULT=0 sau khởi động
FALL	ALERT, LED nháy 2 Hz, còi Active bật/tắt theo nhịp đôi (không cần PWM 4 kHz)
PERSON_UP trước 30 s	IDLE, LED/còi tắt
Nhấn PB1 khi cảnh báo	IDLE, ACK_RECEIVED=1
Gửi CRC sai	Không xử lý sự kiện, không cập nhật ACK_SEQ
Gửi lại cùng SEQ	Không xử lý lại sự kiện
Ngừng heartbeat >1 s	PC13 báo lỗi; FAULT_HB xuất hiện khi nối lại
SELFTEST lúc IDLE	LED/còi bật khoảng 500 ms
FALL kéo dài	Yêu cầu SMS tại 30/330/630/930 s, không có SMS thật với adapter offline
6. Tích hợp SIM
`sms_port.h` định nghĩa giao diện: init/update, request(number,recovery), cancel, done, submitted, ok, busy, remote_ack. Thay adapter `sms_port.c` bằng driver SIM thật đã thống nhất với D. `update` không được chặn vòng lặp; `submitted` chỉ true khi modem xác nhận gửi, `remote_ack` là sự kiện một lần đã xác thực. Adapter hiện trả done khi request nhưng submitted/ok/busy/remote_ack luôn false. Không được hiểu WAIT_ACK là đã gửi SMS thành công. Mốc lịch là thời điểm yêu cầu, không phải thời điểm SMS đến người nhận.
7. Build lại nếu cần sửa source
Trong STM32CubeIDE: File → Import → Existing Projects into Workspace → chọn Fall_Detection_STM32 → Clean/Build. Không Generate Code từ .ioc cũ. Không tích Copy projects into workspace nếu build trực tiếp trong repository local. ELF mới nằm trong Debug/; thay ELF bàn giao sau khi kiểm thử lại. Giữ nguyên cấu hình và giao thức chung khi chưa thống nhất thay đổi với nhóm.
8. Tình trạng kiểm thử và giới hạn
V4 đã build và nạp thành công trên máy C, heartbeat và FALL/LED/còi đã xác nhận với ESP32 Master giả lập. Các bài UP, CRC sai, duplicate, nút, pause, selftest và chuyển trạng thái 30 s đã thử trên V3, chưa xác nhận lại đầy đủ trên V4. Timing chính xác, khung thiếu byte, watchdog, các mốc SMS dài, Jetson và SIM thật chưa nghiệm thu. Một số khung RX toàn 0 có thể xuất hiện lúc khởi động; nếu kéo dài phải kiểm tra kết nối.
V5: build trực tiếp trong repository (0 errors, 0 warnings), nạp thành công (Verified OK) sau khi thử lại. Đã kiểm thử với ESP32 Master giả lập: heartbeat, FALL, PERSON_UP, ACK_SEQ, nút PB1, LED và còi Active kêu nhịp đôi, tắt khi hủy cảnh báo. Chưa kiểm thử lại đầy đủ các bài còn lại.
Cppcheck/MISRA chỉ có báo cáo V4; V5 chưa chạy thành công do không tìm thấy addon misra.py, tạm hoãn phân tích. Không tuyên bố đạt MISRA hoàn toàn. Xem docs để biết chi tiết. Firmware là bản tích hợp đồ án, không sử dụng làm thiết bị cứu hộ thực tế.