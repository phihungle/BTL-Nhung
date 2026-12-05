# SPEC Sản Phẩm Cảnh Báo Ngã 1 Camera (Jetson + STM32F103) Và So Sánh Với Milesight BX108-A

> **Tóm tắt sản phẩm:** Thiết bị cảnh báo té ngã dùng 1 camera IP sẵn có: **Jetson** chạy AI thị giác (`Pose 17 khớp + Tracking đa người + Lọc pha rơi & bất động`), **STM32F103C8T6 (Bluepill)** nắm toàn bộ đồng hồ thời gian thực, điều khiển còi, LED, nhận xác nhận `ACK` (tại chỗ & từ xa) và gửi SMS qua **Module SIM 4G LTE Cat.1 (tương thích chung tập lệnh AT 3GPP cho các mã nhóm đang khảo sát: `A7670C / A7680C / EC200U-CN`)**; đối chiếu trực tiếp với sản phẩm thương mại **Milesight AI Box `BX108-A`**.

---

## 1. Phạm vi và cách hiểu đề bài

- **Phạm vi luồng chức năng:** Gồm 5 bước cốt lõi người dùng nêu (được khóa kín các trường hợp biên để không xảy ra báo động giả hoặc spam SMS vô hạn). Nhận diện khuôn mặt và cử chỉ tay của đề bài lớn nằm ngoài luồng cơ bản này, chỉ được nhắc như hướng mở rộng.
- **Ngữ cảnh triển khai:** Người bệnh hoặc người cao tuổi sinh hoạt trong 1 phòng lắp 1 camera IP.
- **Nguồn dữ liệu khảo sát:** Lấy từ file [01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx](./01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx) (8 sản phẩm).
---

## 2. Yêu cầu chức năng (Functional & Safety Requirements)

5 bước của luồng được ánh xạ 1–1 sang `FR-01` đến `FR-05`, mỗi yêu cầu có tiêu chí đo được để nghiệm thu:

| Mã | Bước trong luồng | Yêu cầu chi tiết | Tiêu chí đo được |
| :---: | :--- | :--- | :--- |
| **`FR-01`** | **1. Camera thấy ngã và nằm bất động** | Jetson phát sự kiện `FALL_CONFIRMED` khi có người chuyển từ đứng/ngồi qua **pha rơi nhanh** sang **tư thế nằm và bất động liên tục `T_LIE`** | `T_LIE` cấu hình được trong `2 đến 5 s`; AI chạy `≥ 15 FPS` |
| **`FR-02`** | **2. Còi bíp bíp + LED nhấp nháy** | STM32 bật còi và LED ngay khi nhận `FALL_CONFIRMED` hợp lệ | Độ trễ phía MCU `≤ 2 ms` (`1 tick FSM + 1 khung SPI 48 µs`); LED `2 Hz`, còi `4 kHz` mẫu 2 xung |
| **`FR-03`** | **3. Trong 30 s, thấy đứng dậy hoặc đi lại thì tắt** | Khi không còn người nào nằm ngã trong phòng (`PERSON_UP`) hoặc có nút `LOCAL_ACK` trong 30 s đầu: STM32 tắt còi và LED, **không gửi SMS** | Cửa sổ = `30 000 ms ± 1 tick`; đứng/đi liên tục `T_UP` mới tính (sơ bộ `1 s = 15 khung`) |
| **`FR-04`** | **4. Không thay đổi thì SMS người thân** | Hết 30 s mà chưa có `PERSON_UP` hoặc `ACK`, STM32 gửi `SMS #1` qua Module SIM 4G LTE Cat.1 (`A7670C / A7680C / EC200U-CN`) bằng Sub-FSM bất đồng bộ | SMS `≤ 160 ký tự GSM-7` (`1 tin`); gửi lại nếu lỗi mạng, tối đa `3 lần thử/tin` (timeout `15 s/lần`) |
| **`FR-05`** | **5. Chưa xác nhận thì nhắc lại mỗi 300 s, tối đa 3 lần** | STM32 gửi nhắc tại `t0 + 330 s`, `t0 + 630 s`, `t0 + 930 s`; dừng ngay khi nhận **`ACK` (bấm nút `PB1` tại chỗ HOẶC người thân nhắn SMS `"ACK"` / gọi nhỡ về SIM)**. Nếu sau 30 s người ngã tự đứng dậy (`PERSON_UP` ở `WAIT_ACK`), dừng nhắc và gửi `1 SMS báo đã an toàn` | Sai lệch chu kỳ `≤ 1 tick (1 ms)` trên `300 000 ms`; thời gian từ `t0` đến SMS nhắc cuối = `930 s (15,5 phút)` |
| **`NFR-01`** | **An toàn độc lập (Fail-Safe)** | Mất kết nối Jetson khi đang báo động (`ALERT / SENDING / WAIT_ACK`) **không được làm hủy báo động**; STM32 bật đèn lỗi hệ thống và tiếp tục đếm gửi SMS | Heartbeat mất `> T_HB` thì LED lỗi `PC13` sáng và cờ `FAULT_HB = 1`; tiến trình báo động vẫn chạy bình thường |

---

## 3. Kiến trúc hệ thống

AI thị giác nằm trên **Jetson**, vi điều khiển **STM32F103 Bluepill** giữ toàn bộ bộ định thời thời gian thực (`1 ms tick`) và điều khiển cảnh báo, hai bên nối bằng bus **`SPI 1 MHz`** có đồng bộ khung bằng sườn lên chân `NSS`:

```mermaid
flowchart TD
    CAM["Camera IP Sẵn Có\n(RTSP H.264, 720p/1080p @ 15 FPS)"] -->|"RTSP / LAN"| JET["Jetson (Môn AI)\nGiải mã, Pose 17 khớp, Multi-ID Tracking\nPha rơi + Nằm bất động T_LIE -> FALL_CONFIRMED"]
    JET <-->|"SPI 1 MHz, Khung 6-byte CRC-8\n(Jetson = Master, PA4 NSS EXTI4 Sync)"| STM["STM32F103C8T6 Bluepill (Môn VXL)\nFSM Cảnh báo + Sub-FSM SMS không chặn\nTick 1 ms (TIM2), IWDG 1 s"]
    STM -->|"PWM 4 kHz (TIM4_CH1 - PB6)"| BUZ["Còi Piezo\n(Bíp kép 150ms / Chu kỳ 1.1s)"]
    STM -->|"GPIO Output (PB0)"| LED["LED Đỏ Cảnh Báo\n(Nhấp nháy 2 Hz, 150 Ω)"]
    STM <-->|"USART1 8N1 (PA9/PA10)\n+ Chân Reset/PWRKEY SIM (PB5)"| SIM["Module SIM 4G LTE Cat.1\n(Chuẩn AT 3GPP: A7670C / A7680C / EC200U)"]
    BTN["Nút ACK Tại Chỗ (PB1 - EXTI1)\n+ Remote ACK qua SMS/Call từ ĐT"] -->|"Xác nhận dừng báo động"| STM
    SIM -->|"Gửi SMS Báo ngã / Nhắc lại / Báo an toàn\n& Nhận SMS 'ACK' phản hồi"| REL["Điện thoại Người thân"]
```

- **Nguyên lý phân tách an toàn:** Jetson chỉ phát thông báo trạng thái thị giác (`FALL_CONFIRMED`, `PERSON_UP`, `HEARTBEAT 15 Hz`). Mọi mốc đếm `30 s` và `300 s × 3` đều do `TIM2` trên STM32 đếm độc lập nên Jetson bị treo giữa chừng hay gửi SMS bị trễ mạng đều không làm trôi mốc thời gian.

---

## 4. SPEC vi xử lý STM32F103 (Ưu tiên)

Toàn bộ mã nguồn Firmware trên `STM32F103C8T6` được phát triển bằng ngôn ngữ `C99` tuân thủ chuẩn an toàn công nghiệp **`MISRA-C:2012`** (chỉ dùng bộ nhớ tĩnh, kiểu độ rộng tường minh `<stdint.h>`, phép toán thời gian không dấu chống tràn, biến chia sẻ ngắt `volatile`, kiểm chứng qua `Cppcheck --addon=misra` và cờ `-Wall -Wextra -Werror`). Ở xung nhịp `72 MHz`, truyền 1 khung `SPI 6 byte @ 1 MHz` mỗi `66,7 ms` chỉ chiếm **`0,072%` thời gian kênh** (`48 µs / 66 667 µs`), và mỗi byte `SPI` (`8 µs`) cung cấp tới **`576` chu kỳ xung nhịp CPU** để phục vụ ngắt.

### 4.1. Vi điều khiển và cây xung nhịp

| Thông số | Giá trị | Cách có được & Lưu ý kỹ thuật |
| :--- | :--- | :--- |
| **Core, Flash, SRAM** | Cortex-M3, `64 KB`, `20 KB` | Datasheet STM32F103x8/xB của STMicroelectronics |
| **`SYSCLK`** | `72 MHz` | Thạch anh ngoài `HSE 8 MHz × PLL 9` |
| **`APB2` / `APB1`** | `72 MHz` / `36 MHz` | Bộ chia `HCLK / 1` và `HCLK / 2` |
| **Clock Timer `APB1`** | `72 MHz` | Vì hệ số chia `APB1 ≠ 1` nên phần cứng tự nhân `2×` xung cấp cho `TIM2, TIM3, TIM4` |
| **Nguồn logic & Tương thích Jetson** | `3,3 V` (`2,0 – 3,6 V`) | Header 40 chân của Jetson xuất mức `3,3 V` qua đệm `TI TXB0108` (yêu cầu tải trở kéo `> 50 kΩ`). Do đó các chân `SPI` của STM32 **tuyệt đối không bật Pull-up/Pull-down nội (`~40 kΩ`)**, giữ dây cáp `< 15 cm` và nối chung `GND` |

### 4.2. Quy hoạch gán chân (Pinout)

| Chân STM32 | Chức năng cấu hình | Nối tới | Ghi chú thiết kế mạch & Firmware |
| :---: | :--- | :--- | :--- |
| **`PA4` / `PA5` / `PA6` / `PA7`** | `SPI1 NSS / SCK / MISO / MOSI` *(Slave)* + **`EXTI4` sườn lên trên `PA4`** | Jetson `SPI1_CS0 / SCLK / MISO / MOSI` | `SPI Mode 0, MSB first`. `PA4, PA5, PA7` đặt `Input Floating` (0 bật trở kéo nội để tương thích `TXB0108`). **Ngắt sườn lên `EXTI4` (`PA4`) dùng để reset đồng bộ khung 6-byte, chống trượt bit (`Bit-Slip`)** |
| **`PA9` / `PA10`** | `USART1 TX / RX` | Module SIM `RXD / TXD` (nhóm 4G Cat.1: `A7670C / A7680C / EC200U-CN`) | `9600` hoặc `115200 bps 8N1` (đồng bộ qua `AT+IPR=9600&W` lúc khởi tạo). Các bo Breakout `A7670C / A7680C / EC200U` có sẵn đệm mức `3,3 V` nối thẳng `STM32`; nếu dùng bản module trần mức `1,8 V / 2,8 V` thì thêm cầu chia áp hoặc IC dịch mức |
| **`PB5`** | `GPIO Output Push-Pull` | Chân `RST / PWRKEY` của Module SIM (qua NPN) | **Kích xung reset cứng Module SIM** (`200 ms`) khi module bị treo mạng hoặc không phản hồi `AT` sau 3 lần thử |
| **`PB6`** | `TIM4_CH1 PWM` | Còi piezo thụ động qua Transistor NPN (`S8050 / 2N2222`) | Tạo sóng vuông `4 kHz` cộng hưởng; không dùng `TIM3_CH1` vì `PA6` đã cấp cho `SPI1_MISO` |
| **`PB0`** | `GPIO Output Push-Pull` | LED đỏ cảnh báo + điện trở hạn dòng `150 Ω` | Dòng tiêu thụ `~8,7 mA` (nằm sâu dưới giới hạn `25 mA/chân` của `STM32F103`) |
| **`PB1`** | `EXTI1`, `Input Pull-up` nội | Nút nhấn **`LOCAL_ACK`** nối xuống `GND` | Chống rung phần mềm `T_DEB = 20 ms` theo tick `1 ms` |
| **`PC13`** | `GPIO Output` (Active-Low) | LED xanh trên board Bluepill = Đèn trạng thái lỗi | Sáng liên tục khi mất Heartbeat từ Jetson (`FAULT_HB = 1`); nháy nhanh khi lỗi SIM (`SIM_OK = 0`) |
| **`PA13` / `PA14`** | `SWDIO / SWCLK` | Mạch nạp `ST-Link V2` | Nạp firmware và gỡ lỗi thời gian thực |

### 4.3. Cấu hình Ngoại vi, Đồng bộ SPI và Nguồn công suất

| Ngoại vi | Cấu hình chi tiết | Con số tính toán & Cơ chế bảo vệ |
| :---: | :--- | :--- |
| **`TIM2`** | Bộ định thời Tick `1 ms` | `PSC = 7199`, `ARR = 9`: $72\text{ MHz} / 7200 / 10 = 1000,000\text{ Hz}$ (`sai số 0%`). Biến `uint32_t g_tick_ms` tràn sau `49,71 ngày` nên mọi phép so sánh thời gian bắt buộc viết dạng không dấu `(uint32_t)(now - t_mark) >= duration` |
| **`TIM4_CH1`** | PWM Còi `4 kHz` | `PSC = 17`, `ARR = 999`, `CCR1 = 500`: $72\text{ MHz} / 18 / 1000 = 4000,0\text{ Hz}$, `Duty = 50%`. Bật/tắt tiếng bíp bằng cách gán `CCR1 = 500` (kêu) hoặc `CCR1 = 0` (tắt) |
| **`SPI1` + `EXTI4`** | Slave, Mode 0, 8-bit, ngắt `RXNE` (`Priority = 0`) + Ngắt `EXTI4` sườn lên `PA4` (`Priority = 1`) | • `SCK = 1 MHz` (tối đa của F103 là `18 Mbit/s`, dự phòng `18×`).<br>• **Cơ chế chống trượt bit (`Bit-Slip Recovery`):** Khi `PA4 (NSS)` kéo lên cao kết thúc khung, ISR `EXTI4` kiểm tra nếu `rx_count == 6` thì xử lý gói và nạp sẵn 6 byte phản hồi tiếp theo; nếu `rx_count != 6` (do gai nhiễu `SCK`), lập tức reset `SPI1` (`SPE = 0 → 1`) và đặt `rx_count = 0` để khung sau luôn đồng bộ 100% |
| **`USART1`** | `9600 bps 8N1`, ngắt `RXNE` + Ring Buffer `256 bytes` | `BRR = 0x1D4C` (`USARTDIV = 36 MHz / (16 × 9600) = 234,375` trên `APB1` hoặc `72 MHz / (16 × 9600) = 468,75 = 0x1D4C` trên `APB2`, `sai số 0,00%`). Dùng `9600 baud` cố định để tránh tràn đệm module SIM khi nhận chuỗi URC dài |
| **`IWDG`** | Watchdog độc lập (`~1,0 s`) | `Prescaler = 32`, `Reload = 1249` $\rightarrow T_{\text{IWDG}} = 32 \times 1250 / 40\text{ kHz} = 1,000\text{ s}$. Do xung `LSI` thực tế dao động `30 – 60 kHz` nên thời gian tràn thực tế là **`0,67 s – 1,33 s`**. Vì vậy **mọi hàm trong vòng lặp chính (bao gồm cả gửi SMS) tuyệt đối không được chặn quá `10 ms` (`<< 0,67 s`)** |

- **Thiết kế nguồn linh hoạt cho các dòng Module SIM 4G (`A7670C / A7680C / EC200U-CN`):** Đường cấp nguồn cho module SIM (`5,0 V VIN` đối với bo Breakout có sẵn hạ áp nội, hoặc `VBAT 3,8 – 4,2 V` đối với bo cấp trực tiếp) phải đi từ mạch hạ áp xung `LM2596S` riêng có dòng đỉnh **`≥ 2,0 A`** (kèm tụ hóa `1000 µF` + tụ gốm `100 nF`), tách biệt hoàn toàn khỏi đường `3,3 V` của `STM32F103` để xung dòng `1,5 – 2,0 A` lúc phát sóng LTE không làm sụt áp reset MCU. Kiểm chứng độ sụt áp bằng Oscilloscope tại `TC-09`.

---

### 4.4. Máy trạng thái cảnh báo trung tâm (`Alert_FSM`)

`Alert_FSM` thực thi mỗi tick `1 ms`, hoàn toàn không chặn (`non-blocking`). Mọi mốc gửi SMS nhắc lại (`t0 + 30 s`, `t0 + 330 s`, `t0 + 630 s`, `t0 + 930 s`) được so sánh trực tiếp với gốc tuyệt đối `t0` nên thời gian chờ mạng di động gửi SMS không làm trôi chu kỳ `300 s`:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ALERT: Nhận FALL_CONFIRMED\n(Ghi t0 = now, n_sms = 0)
    ALERT --> IDLE: Nhận PERSON_UP hoặc LOCAL_ACK\n(Tắt còi + LED, 0 gửi SMS)
    ALERT --> SENDING: (now - t0) >= 30 000 ms\n(Tăng n_sms = 1, bắt đầu gửi SMS #1)
    SENDING --> IDLE: Nhận LOCAL_ACK hoặc REMOTE_ACK\n(Tắt còi + LED, hủy retry SMS)
    SENDING --> SEND_RECOVERY: Nhận PERSON_UP khi n_sms >= 1\n(Người tự đứng dậy sau 30s)
    SENDING --> WAIT_ACK: Sub-FSM gửi xong SMS thứ n\n(Hoặc hết 3 lần retry của tin thứ n)
    WAIT_ACK --> IDLE: Nhận LOCAL_ACK hoặc REMOTE_ACK\n(Người thân đã xác nhận -> Tắt còi + LED)
    WAIT_ACK --> SEND_RECOVERY: Nhận PERSON_UP\n(Gửi 1 SMS báo đã tự đứng dậy an toàn)
    WAIT_ACK --> SENDING: (now - t0) >= (30s + n_sms * 300s) VÀ n_sms < 4\n(Tăng n_sms = 2, 3, 4 -> Gửi SMS nhắc)
    WAIT_ACK --> EXHAUSTED: Đã gửi xong n_sms = 4 VÀ hết 930s chưa có ACK
    SEND_RECOVERY --> IDLE: Gửi xong 1 tin SMS "[AN TOAN] Da dung day"
    EXHAUSTED --> IDLE: Nhận LOCAL_ACK, REMOTE_ACK hoặc PERSON_UP
```

| Trạng thái | Đầu ra Còi & LED | Điều kiện thoát & Chuyển trạng thái | Thời gian định mức |
| :---: | :--- | :--- | :---: |
| **`IDLE`** | Còi tắt, LED đỏ tắt | Nhận `FALL_CONFIRMED` hợp lệ $\rightarrow$ Ghi `t0 = now`, đặt `n_sms = 0`, sang `ALERT` | Chờ 24/7 |
| **`ALERT`** | Còi `"bíp bíp"` (`4 kHz`) + LED đỏ `2 Hz` | • Nhận `PERSON_UP` hoặc `LOCAL_ACK` $\rightarrow$ Tắt còi + LED, về `IDLE` (`0 gửi SMS`).<br>• Khi `(now - t0) >= 30 000 ms` $\rightarrow$ Đặt `n_sms = 1`, kích hoạt `AT_SMS_SubFSM`, sang `SENDING` | `30 000 ms` |
| **`SENDING`** | Giữ còi + LED (trừ khi đã nhận `ACK` / `PERSON_UP`) | • **Nếu nhận `LOCAL_ACK` hoặc `REMOTE_ACK`:** Tắt còi + LED ngay lập tức, hủy các lượt retry còn lại, về `IDLE`.<br>• **Nếu nhận `PERSON_UP`:** Tắt còi + LED ngay; nếu `SMS #1` chưa phát đi thì hủy và về `IDLE`, nếu đã phát `SMS #1` thì sang `SEND_RECOVERY`.<br>• Khi `AT_SMS_SubFSM` báo hoàn tất (hoặc hết 3 lần thử) $\rightarrow$ Sang `WAIT_ACK` | Tối đa `15 s × 3 lần thử` (Sub-FSM không chặn) |
| **`WAIT_ACK`** | Giữ còi `"bíp bíp"` + LED đỏ `2 Hz` | • **Nhận `LOCAL_ACK` hoặc `REMOTE_ACK` (SMS `"ACK"` / Call từ người thân):** Tắt còi + LED, về `IDLE`.<br>• **Nhận `PERSON_UP` (người ngã tự đứng dậy sau khi đã gửi SMS báo nguy):** Tắt còi + LED, chuyển sang `SEND_RECOVERY` để nhắn 1 tin báo an toàn.<br>• Khi `(now - t0) >= 30 000 + n_sms * 300 000` và `n_sms < 4` $\rightarrow$ Tăng `n_sms` (`2, 3, 4`), quay lại `SENDING`.<br>• Khi `n_sms == 4` và `(now - t0) >= 930 000 ms` $\rightarrow$ Sang `EXHAUSTED` | `300 000 ms` mỗi chu kỳ nhắc |
| **`SEND_RECOVERY`** | Còi tắt, LED đỏ tắt | Gửi 1 tin SMS ngắn: `"[AN TOAN] Nguoi nha da tu dung day di lai binh thuong."` để người thân đã nhận `SMS #1..#4` trước đó yên tâm $\rightarrow$ Xong về `IDLE` | `< 15 s` |
| **`EXHAUSTED`** | **Còi bíp thưa nhắc nhở** (`1 xung 150 ms mỗi 5 s`) + LED đỏ nháy `2 Hz` | Dừng gửi thêm SMS để không spam mạng, nhưng **giữ tiếng bíp thưa mỗi 5 giây** để người đi ngang hành lang vẫn phát hiện nạn nhân đang nằm trong phòng. Thoát về `IDLE` khi có `LOCAL_ACK`, `REMOTE_ACK` hoặc `PERSON_UP` | Duy trì cho tới khi có người tiếp cận |

- **Các mốc gửi SMS tuyệt đối tính từ `t0`:** `SMS #1` tại `t0 + 30 s` (tin gốc), `SMS #2` tại `t0 + 330 s` (nhắc lần 1), `SMS #3` tại `t0 + 630 s` (nhắc lần 2), `SMS #4` tại `t0 + 930 s` (nhắc lần 3 – tổng cộng `1 tin gốc + 3 tin nhắc`, cấu hình qua hằng số `#define N_SMS_TOTAL (4U)`).

---

### 4.5. Giao thức SPI `Jetson ↔ STM32`

Jetson là `SPI Master`, gửi định kỳ **1 khung 6 byte mỗi khung hình (`15 Hz`, chu kỳ `66,7 ms`)**. Mỗi khung vừa truyền lệnh sự kiện vừa đóng vai trò `Heartbeat`. Ở xung nhịp `SCK = 1 MHz`, 1 khung 6 byte (`48 bit`) chỉ tốn đúng **`48 µs`**.

#### Cấu trúc khung 6-byte song công (`Full-Duplex 6-Byte Frame`)

| Byte | Chiều `Jetson → STM32 (MOSI)` | Chiều `STM32 → Jetson (MISO)` |
| :---: | :--- | :--- |
| **`0`** | `0xA5` (`SOF_MOSI`) | `0x5A` (`SOF_MISO`) |
| **`1`** | `CMD` *(Mã lệnh)* | `STATE` *(Trạng thái `Alert_FSM`: `0=IDLE, 1=ALERT, 2=SENDING, 3=WAIT_ACK, 4=RECOVERY, 5=EXHAUSTED`)* |
| **`2`** | `ARG` *(Tham số lệnh)* | `FLAGS`: `b0 = SIM_OK`, `b1 = SMS_BUSY`, `b2 = ACK_RECEIVED`, `b3 = FAULT_HB`, `b4..b7 = n_sms_sent` |
| **`3`** | `SEQ` *(Số thứ tự lệnh sự kiện `0..255`)* | `ACK_SEQ` *(Giá trị `SEQ` của khung hợp lệ gần nhất mà STM32 đã nhận đúng `CRC-8`)* |
| **`4`** | `CRC-8` của `Byte[0..3]` *(Đa thức `0x07`, Init `0x00`)* | `CRC-8` của `Byte[0..3]` *(Đa thức `0x07`, Init `0x00`)* |
| **`5`** | `0x5A` (`EOF_MOSI`) | `0xA5` (`EOF_MISO`) |

#### Tập mã lệnh `CMD` và tham số `ARG`

| `CMD` | Tên lệnh | Giá trị `ARG` | Quy tắc tăng `SEQ` |
| :---: | :--- | :--- | :--- |
| **`0x01`** | `HEARTBEAT` | `0`: Không có người; `1`: Mọi người bình thường; `2`: Đang có người nằm (đang đếm `T_LIE` hoặc đã ngã) | Giữ nguyên `SEQ` của lệnh sự kiện gần nhất |
| **`0x10`** | `FALL_CONFIRMED` | **`Active_Fallen_Count`** (`1..15`: Số `Track ID` hiện đang ở trạng thái ngã xác nhận) | Tăng `SEQ = (SEQ + 1) & 0xFF` khi phát sự kiện mới |
| **`0x11`** | `PERSON_UP` | **`0`** *(Chỉ phát khi `Active_Fallen_Count` giảm về `0` – mọi người bị ngã trong phòng đều đã đứng dậy)* | Tăng `SEQ = (SEQ + 1) & 0xFF` khi phát sự kiện mới |
| **`0x20`** | `SELFTEST` | `0`: Kích còi + LED thử nghiệm trong `500 ms` (chỉ có hiệu lực khi STM32 đang ở `IDLE`) | Tăng `SEQ = (SEQ + 1) & 0xFF` |

#### Quy tắc bắt tay `ACK_SEQ` Pipeline 2 nhịp
1. Khi STM32 nhận đủ 6 byte và kiểm tra đúng `SOF (0xA5)`, `EOF (0x5A)` và `CRC-8`:
   - STM32 lập tức cập nhật biến `g_last_valid_seq = rx_buf[3]` **bất kể `Alert_FSM` có chuyển trạng thái hay không** (nhờ đó lệnh bất biến gửi lặp vẫn được xác nhận `ACK_SEQ = SEQ` để Jetson dừng retry).
   - STM32 đóng gói sẵn mảng `tx_buf[6]` (chứa `ACK_SEQ = g_last_valid_seq`) nạp chờ vào thanh ghi `SPI1->DR` cho khung tiếp theo.
2. Ở phía Jetson: Khi phát một sự kiện mới (`FALL_CONFIRMED` hoặc `PERSON_UP`) với `SEQ = N` tại **Khung thứ $k$**, phản hồi `MISO` nhận về ngay trong Khung $k$ là ảnh chụp từ trước nên chứa `ACK_SEQ = N - 1`. **Jetson sẽ kiểm tra kết quả `ACK_SEQ == N` ở phản hồi `MISO` của Khung thứ $k+1$ (`66,7 ms` sau)**. Chỉ khi ở Khung $k+1$ mà `ACK_SEQ != N` (do nhiễu đường truyền làm hỏng Khung $k$) thì Jetson mới phát lại lệnh đó ở Khung $k+2$.
3. **Độ tin cậy của `CRC-8` (Đa thức `0x07`, từ mã 40 bit = 32 bit dữ liệu + 8 bit CRC):** Phát hiện **100% mọi lỗi 1 bit, 2 bit và 3 bit** (`0` bỏ sót trên `40`, `780` và `9 880` tổ hợp lỗi); tỷ lệ bỏ sót lỗi 4 bit chỉ là `0,795%` (`727 / 91 390` tổ hợp). Vector kiểm thử chuẩn: `crc8("123456789") = 0xF4`.

---

### 4.6. Còi và LED cảnh báo

| Hạng mục | Giá trị | Cách có được & Cơ sở kỹ thuật |
| :--- | :--- | :--- |
| **Tần số PWM còi** | `4 000 Hz` (`Duty 50%`) | Tần số cộng hưởng âm lượng cực đại của đa số còi piezo thụ động `12 mm` và nằm trong dải nhạy nhất của thính giác người (`2 – 4 kHz`) |
| **Mẫu âm thanh `"bíp bíp"`** | Xung `150 ms` – Nghỉ `100 ms` – Xung `150 ms` – Nghỉ `700 ms` *(Chu kỳ `1 100 ms`)* | Ở trạng thái `EXHAUSTED` (sau 15,5 phút), đổi sang mẫu tiết kiệm: `1 xung 150 ms – Nghỉ 4 850 ms` *(Chu kỳ `5 000 ms`)* |
| **Tần số nháy LED đỏ (`PB0`)** | `2 Hz`, `Duty 50%` *(Sáng `250 ms`, Tắt `250 ms`)* | Nằm giữa dải tần số nhấp nháy cảnh báo khẩn cấp (`1,4 – 2,8 Hz`) |
| **Điện trở hạn dòng LED (`PB0`)** | Chọn **`150 Ω`** (dãy chuẩn `E12`), dòng `I_LED = 8,7 mA` | $R = (3,3\text{ V} - 2,0\text{ V}) / 10\text{ mA} = 130\text{ }\Omega \rightarrow$ chọn `150 Ω`, an toàn tuyệt đối cho giới hạn `25 mA/pin` của STM32F103 |
| **Điều khiển không chặn** | Cập nhật hoàn toàn bằng phép chia lấy dư `(now - t0) % 1100` và `(now - t0) % 500` trong mỗi tick `1 ms` | Tuyệt đối không dùng hàm `delay_ms()` làm chặn `SPI1`, `USART1` và `IWDG` |

---

### 4.7. Giao thức gửi SMS & Nhận `REMOTE_ACK` qua Module SIM

Vì `IWDG` yêu cầu vòng lặp chính của STM32 không bao giờ bị chặn quá **`0,67 s`**, trong khi mạng di động cần **`2 – 15 s`** để hoàn tất một lệnh `AT+CMGS`, toàn bộ giao tiếp `USART1` với Module SIM 4G LTE Cat.1 (**thiết kế độc lập phần cứng, tương thích chung `SIMCom A7670C`, `SIMCom A7680C`, `Quectel EC200U-CN`, `SIM7600`**) bắt buộc thực thi bằng **Bộ đệm vòng ngắt `RX` (`Ring Buffer 256 B`)** kết hợp **Máy trạng thái con bất đồng bộ (`AT_SMS_SubFSM`)**:

#### 4.7.1. Cấu hình khởi tạo Module SIM lúc bật nguồn
1. `AT\r\n` $\rightarrow$ Chờ `OK` (kiểm tra kết nối UART).
2. `ATE0\r\n` $\rightarrow$ Tắt nhại lệnh (Echo Off).
3. `AT+CMGF=1\r\n` $\rightarrow$ Chọn chế độ SMS văn bản (`Text Mode`, bảng mã `GSM-7`, tối đa `160 ký tự/tin`).
4. `AT+CNMI=2,2,0,0,0\r\n` và `AT+CLIP=1\r\n` $\rightarrow$ Bật đẩy trực tiếp nội dung SMS mới (`+CMT:`) và số gọi đến (`+CLIP:`) qua UART về STM32 để bắt sự kiện **`REMOTE_ACK` từ điện thoại người thân**.
5. `AT+CREG?\r\n` $\rightarrow$ Kiểm tra đăng ký mạng (`+CREG: 0,1` hoặc `0,5` là thành công $\rightarrow$ bật cờ `FLAGS.SIM_OK = 1`).

#### 4.7.2. Máy trạng thái con gửi SMS không chặn (`AT_SMS_SubFSM` chạy mỗi tick `1 ms`)

| Trạng thái con (`Sub-State`) | Lệnh phát qua `USART1 TX` | Điều kiện chuyển tiếp (Đọc từ `RX Ring Buffer`) | Timeout tối đa | Xử lý khi Timeout / Lỗi (`ERROR`) |
| :---: | :--- | :--- | :---: | :--- |
| **`SMS_SUB_IDLE`** | Không phát | Khi `Alert_FSM` yêu cầu gửi tin thứ `n` (`1..4` hoặc `RECOVERY`) $\rightarrow$ Đặt `retry = 0`, sang `SMS_SUB_SET_TEXT` | - | - |
| **`SMS_SUB_SET_TEXT`** | `AT+CMGF=1\r\n` | Nhận `"OK"` $\rightarrow$ Sang `SMS_SUB_CMD_CMGS` | `1 000 ms` | Tăng `retry`; nếu `retry < 3` thử lại, nếu `retry == 3` kích chân `PB5` reset SIM |
| **`SMS_SUB_CMD_CMGS`** | `AT+CMGS="+84xxxxxxxxx"\r\n` | Nhận ký tự nhắc **`">"`** (`0x3E`) $\rightarrow$ Sang `SMS_SUB_SEND_BODY` | `2 000 ms` | Gửi `0x1B (ESC)` hủy lệnh treo, tăng `retry`, quay lại `SMS_SUB_SET_TEXT` |
| **`SMS_SUB_SEND_BODY`** | Chuỗi nội dung SMS + byte **`0x1A` (`Ctrl+Z`)** | Chuyển ngay sang `SMS_SUB_WAIT_NET_ACK` trong tick tiếp theo | `50 ms` | - |
| **`SMS_SUB_WAIT_NET_ACK`** | Chờ phản hồi trạm BTS (vẫn nạp `IWDG` mỗi `1 ms`!) | Nhận **`"+CMGS:"`** kèm **`"OK"`** $\rightarrow$ Báo `SMS_DONE_OK` cho `Alert_FSM`, về `SMS_SUB_IDLE` | **`15 000 ms`** | Nếu nhận `"ERROR"` hoặc quá `15 s`: tăng `retry` (`tối đa 3 lần/tin`). Nếu cả 3 lần thất bại: kích `PB5` reset SIM (`200 ms`), đặt `FLAGS.SIM_OK = 0` và chuyển `Alert_FSM` sang `WAIT_ACK` để không kẹt hệ thống |

#### 4.7.3. Nội dung tin nhắn chuẩn (`≤ 160 ký tự GSM-7`, không dấu để gói gọn trong 1 SMS)
- **Tin báo ngã & nhắc lại (`n = 1..4`):**
  ```text
  [CANH BAO NGA #n/4] Phat hien nguoi nha nga bat dong tai phong! Da qua XX phut chua co phan hoi. Nhan tin "ACK" hoac goi lai so nay de xac nhan.
  ```
  *(Độ dài: `144 ký tự < 160 ký tự` = đúng 1 SMS tiêu chuẩn).*
- **Tin báo thu hồi khi người ngã tự đứng dậy sau 30 s (`SEND_RECOVERY`):**
  ```text
  [AN TOAN] Nguoi nha da tu dung day va di lai binh thuong. He thong da tat bao dong.
  ```
  *(Độ dài: `83 ký tự < 160 ký tự`).*

---

### 4.8. Xác nhận `ACK` (Tại chỗ & Từ xa), Watchdog và An toàn

1. **`LOCAL_ACK` (Nút nhấn `PB1` tại chỗ):** Ngắt `EXTI1` phát hiện cạnh xuống, kết hợp bộ lọc chống rung theo tick `1 ms`: chỉ xác nhận khi chân `PB1` giữ mức thấp liên tục đủ **`T_DEB = 20 ms`** (sẽ hiệu chuẩn bằng Oscilloscope ở `TC-06`).
2. **`REMOTE_ACK` (Xác nhận từ xa của người thân):** Bộ phân tích chuỗi nền (`URC Parser`) trên `USART1 RX Ring Buffer` liên tục quét các dòng `+CMT:` và `+CLIP:`. Nếu số điện thoại khớp với số người thân đã lưu và nội dung SMS chứa `"ACK"` / `"OK"` (không phân biệt hoa thường) hoặc có cuộc gọi đến từ số người thân, cờ `REMOTE_ACK` được bật.
3. **Tác động của `ACK`:** Bất kỳ `LOCAL_ACK` hay `REMOTE_ACK` hợp lệ nào ở `ALERT`, `SENDING`, `WAIT_ACK`, `EXHAUSTED` đều ngay lập tức tắt còi, tắt LED đỏ, hủy các lượt gửi SMS nhắc lại và đưa `Alert_FSM` về `IDLE`.
4. **Độc lập sống còn (`NFR-01`):** Nếu mất khung `SPI Heartbeat` từ Jetson quá `T_HB` (sơ bộ `1 000 ms = 15 khung`) trong khi đang ở `ALERT`, `SENDING` hoặc `WAIT_ACK`, STM32 bật cờ `FAULT_HB = 1` và sáng đèn `PC13`, nhưng **vẫn giữ nguyên tiến trình đếm thời gian và gửi đủ các tin SMS cứu người**.

---

## 5. SPEC AI trên Jetson

Jetson thu luồng video từ camera IP qua `RTSP`, chạy mô hình ước lượng tư thế **17 khớp xương** kèm **Multi-Person Tracking**, kiểm tra **chuỗi chuyển động từ Pha rơi sang Pha nằm bất động** và gửi khung `SPI 6-byte` (`15 Hz`) sang STM32:

| Khâu xử lý | Yêu cầu kỹ thuật | Giá trị, Công thức & Cách hiệu chuẩn |
| :--- | :--- | :--- |
| **1. Thu hình (`Ingest`)** | `RTSP / ONVIF`, nén `H.264`, 1 camera IP | Độ phân giải `720p` hoặc `1080p`, tốc độ **`15 FPS`** (chu kỳ khung `66,7 ms`) |
| **2. Tốc độ suy luận** | Duy trì **`≥ 15 FPS`** liên tục | Tối thiểu lý thuyết `6,7 FPS = (3 − 1) / 0,3 s` để thu được $\ge 3$ mẫu tính vận tốc/gia tốc trong pha rơi ngắn nhất (`300 ms`); chọn `15 FPS` thu được `4,5 khung` trong pha rơi nhanh và `29 khung` trong pha ngã trung bình (`1,946 s`) |
| **3. Mô hình Pose & Tracking** | **17 khớp chuẩn COCO** + **Theo dõi đa người (`ByteTrack / IoU ID`)** | Duy trì `Track ID` riêng và hàng đợi lịch sử tư thế $\mathcal{H}^{(k)}$ cho từng người thứ $k$ trong phòng |
| **4. Pha chuyển trạng thái rơi (`FALL_IMPACT`)** | Trước khi vào trạng thái nằm, `Track ID` phải có **tốc độ hạ trọng tâm thân trên $v_y > V_{\text{fall}}$** (hoặc tốc độ đổ góc lưng $\Delta\theta / \Delta t > \omega_{\text{fall}}$) trong cửa sổ `< 1,0 s`, và nằm ngoài vùng giường ngủ (`Bed Exclusion ROI` nếu có) | $y_{\text{upper}}(t) = (y_0 + y_5 + y_6)/3$; $v_y(t) = [y_{\text{upper}}(t) - y_{\text{upper}}(t-\Delta t)] / (\max(W_{\text{bbox}}, H_{\text{bbox}}) \cdot \Delta t)$. **Giúp phân biệt tuyệt đối người bị ngã đột ngột với người chủ động từ từ nằm xuống giường/sofa!** |
| **5. Tư thế nằm sàn** | Góc trục cột sống so với phương thẳng đứng **`θ_torso > 60°`** VÀ tỷ lệ khung bao **`W/H > 1,15`** | Dựa trên hình học 17 khớp xương (Kong et al., 2025; Alam et al., 2026); hiệu chuẩn bằng đường cong `ROC` trên tập video thực nghiệm của nhóm |
| **6. Bất động hậu va chạm** | Năng lượng dịch chuyển khớp **`E_motion < ε`** trên cửa sổ trượt | $E_{\text{motion}}(t) = \frac{1}{17 D_{\text{diag}}}\sum_{i=0}^{16} \lVert \mathbf{P}_i(t) - \mathbf{P}_i(t-1) \rVert_2 < \epsilon$; ngưỡng $\epsilon$ đo từ dữ liệu người nằm yên thực tế |
| **7. Xác nhận ngã (`FALL_CONFIRMED`)** | Sau `FALL_IMPACT`, duy trì tư thế nằm + bất động liên tục **`T_LIE` (`2 đến 5 s`)** | Số khung bất động liên tiếp $L = T_{\text{LIE}} \times \text{FPS} = 30 \sim 75\text{ khung}$ (mặc định `3 s = 45 khung`) $\rightarrow$ Thêm `Track ID` vào tập người đang ngã $\mathcal{F}(t)$ và phát `CMD = 0x10` |
| **8. Người đã đứng dậy (`PERSON_UP`)** | Một `Track ID` trong tập $\mathcal{F}(t)$ được xóa khỏi $\mathcal{F}(t)$ khi thoát tư thế nằm (`θ_torso < 35°` và `W/H < 0,85`) liên tục trong **`T_UP = 1,0 s` (`15 khung`)** | **Quy tắc đa người:** Jetson chỉ phát `CMD = 0x11 (PERSON_UP)` sang STM32 khi **tập người đang ngã trở về rỗng (`N_fallen(t) == 0`)**, đảm bảo người khác đi ngang hoặc chỉ 1 trong 2 người đứng dậy không làm hủy báo động của người còn nằm |

- **Quy chuẩn lắp đặt camera:** Lắp ở độ cao **`2,8 – 3,0 m`**, góc nghiêng **`15° – 20°`**, khoảng cách tới vùng giám sát **`3 – 10 m`** để nhìn rõ toàn thân (`> 95%`), kế thừa từ hướng dẫn lắp đặt của `Milesight`.
- **Tổng độ trễ từ lúc chạm sàn nằm yên đến khi còi hú:** $T_{\text{total}} = T_{\text{LIE}} + T_{\text{frame\_max}} (66,7\text{ ms}) + T_{\text{STM32}} (2\text{ ms}) \approx \mathbf{2,07\text{ s} \sim 5,07\text{ s}}$.

---

## 6. So sánh với sản phẩm thương mại Milesight BX108-A

`Milesight BX108-A` mạnh hơn ở quy mô xử lý đa kênh công nghiệp (`8 kênh 4K`), dải nhiệt độ khắc nghiệt và tích hợp hệ thống quản trị `VMS` phòng trực; trong khi đó, **sản phẩm của nhóm vượt trội ở quy trình phản ứng khẩn cấp khép kín tại hộ gia đình** (*Còi + LED tại chỗ $\rightarrow$ Cửa sổ tự hủy báo giả 30 s $\rightarrow$ Nhắn tin SMS trực tiếp tới người thân $\rightarrow$ Nhắc lại mỗi 300 s kèm xác nhận `ACK` 2 chiều & tin nhắn báo an toàn*).

### 6.1. So sánh phần cứng và thông số kỹ thuật

| Hạng mục | Milesight AI Box `BX108-A` | Sản phẩm của Nhóm (`Jetson + STM32F103`) |
| :--- | :--- | :--- |
| **Số kênh Camera hỗ trợ** | Tối đa `8 kênh` đồng thời | `1 kênh` (tối ưu cho phòng người cao tuổi / bệnh nhân) |
| **Giải mã & Đầu vào Video** | `H.264 / H.265`; `1080p, 1440p, 2160p (8MP/4K)` qua `RTSP / ONVIF` | `H.264`; `720p` hoặc `1080p @ 15 FPS` qua `RTSP / ONVIF` |
| **Kiến trúc Bộ xử lý** | 1 SoC nhúng chạy `Embedded Linux` (không công bố tên chip và TOPS) | **Kiến trúc Kép chống lỗi:** `Jetson` (chạy AI) + `STM32F103 72 MHz` (độc lập thời gian thực & báo động) |
| **Giao tiếp mạng** | `2 × RJ45 100/1000 Mbps` | Cổng Ethernet / Wi-Fi trên Jetson nhận luồng `RTSP` |
| **Ngõ vào / Ngõ ra Báo động** | `4 × Alarm In`, **`4 × Alarm Out`** (tiếp điểm rơ-le khô); `2 × RS-485`; `Audio 1 In / 1 Out` | **Tích hợp sẵn trên bo:** Còi piezo `4 kHz`, LED đỏ `2 Hz`, Module SIM 4G (`SMS`), Nút `LOCAL_ACK` |
| **Nguồn cấp** | `DC 12 V ± 10%, 3,33 A` (`công suất danh định ~13 W, max 40 W`) | `5 V` cho Jetson & STM32 + Nhánh nguồn riêng `4,0 V ≥ 2 A` cho Module SIM |
| **Kích thước & Nhiệt độ** | `229 × 193 × 49 mm`, `1,96 kg`; `-30°C ~ +70°C` | Nhỏ gọn đặt trong phòng; dải nhiệt phòng tiêu chuẩn `0°C ~ +50°C` |
| **Thuật toán Phát hiện ngã** | Luật `Fall Detection` trong gói *Behavioral Alarm* (tối đa 4 luật con/kênh) | **Pose 17 khớp COCO + Multi-ID Tracking + Kiểm tra Pha rơi $v_y$ + Bất động `T_LIE`** |

### 6.2. So sánh theo 5 bước luồng chức năng người dùng

| Bước trong luồng | Milesight AI Box `BX108-A` | Sản phẩm của Nhóm (`Jetson + STM32`) |
| :--- | :--- | :--- |
| **1. Phát hiện ngã & nằm bất động** | Có luật `Fall Detection`; lọc theo vùng đa giác `ROI`, kích thước hộp bao và thời gian duy trì | Pose 17 khớp + Pha rơi $v_y$ + Xác nhận nằm bất động `T_LIE = 2..5 s` |
| **2. Còi `"bíp bíp"` + LED tại chỗ** | **Không có còi/LED cảnh báo gắn sẵn**; phải tự đấu nối thêm nguồn và còi rời vào chân rơ-le `Alarm Out` | **Tích hợp sẵn:** Còi `4 kHz` mẫu 2 xung + LED đỏ `2 Hz` kích hoạt trong `≤ 2 ms` |
| **3. Tự hủy nếu đứng dậy trong 30 s** | Datasheet không nêu cơ chế đếm ngược 30 s hủy báo động tại chỗ (tính năng này kế thừa từ *AltumView Sentinare*) | **Có (`30 000 ms`):** Tự tắt còi/LED và không gửi SMS nếu người ngã tự đứng dậy (`PERSON_UP`) hoặc bấm `LOCAL_ACK` |
| **4. Gửi thông báo cho người thân** | Đẩy sự kiện về phần mềm máy tính **`Milesight VMS`** ở phòng trực; **không có module SIM gửi SMS trực tiếp** | **Gửi SMS trực tiếp** qua sóng di động tới điện thoại người thân (không cần Internet hay máy tính trực) |
| **5. Nhắc lại mỗi 300 s & Xác nhận `ACK`** | Không có chu kỳ nhắc lại SMS và không có cơ chế người thân nhắn `ACK` dừng nhắc | **Có:** Nhắc lại mỗi `300 s` (tối đa `3 lần nhắc`), dừng ngay khi bấm nút `PB1` hoặc người thân **nhắn SMS `"ACK"` / gọi lại**, kèm **SMS báo an toàn** nếu người ngã tự đứng dậy sau 30 s |

---

## 7. Kế hoạch kiểm thử và nghiệm thu (Test Cases & Calibration)

| Mã TC | Hạng mục kiểm thử | Cách đo & Thiết bị kiểm định | Tiêu chí Đạt (Pass Criteria) |
| :---: | :--- | :--- | :--- |
| **`TC-01`** | `FR-01, FR-02`: Độ trễ kích còi & LED | Kẹp Logic Analyzer vào chân `PA4 (NSS)`, `PB6 (Còi)`, `PB0 (LED)`; đo từ sườn lên `PA4` của khung `FALL_CONFIRMED` tới xung đầu tiên trên `PB6` và `PB0` | Độ trễ **`≤ 2,0 ms`**; còi và LED bật đồng thời |
| **`TC-02`** | Chuẩn tần số & Mẫu nhịp Còi, LED | Đo bằng Logic Analyzer / Oscilloscope trên `PB6` và `PB0` trong 5 giây | `PB6`: `4000 Hz ± 1%`, mẫu `150-100-150-700 ms` (`chu kỳ 1100 ms`); `PB0`: `2,0 Hz` (`250/250 ms`) |
| **`TC-03`** | `FR-03`: Tự hủy khi đứng dậy trong 30 s | Cho người đứng dậy ở giây thứ 10 (`Jetson` gửi `PERSON_UP` khi `Active_Fallen == 0`) | Còi và LED tắt ngay (`≤ 70 ms`); không có lệnh `AT+CMGS` nào phát ra trên `PA9` |
| **`TC-04`** | `FR-04`: Độ chính xác mốc gửi `SMS #1` | Đo khoảng thời gian từ lúc nhận `FALL_CONFIRMED` (`t0`) đến byte đầu tiên của lệnh `AT+CMGS` trên `PA9 (USART1_TX)` | **`t0 + 30 000 ms ± 2 ms`**; điện thoại người thân nhận được `SMS #1` |
| **`TC-05`** | `FR-05`: Chu kỳ nhắc 300 s & Xác nhận `LOCAL_ACK` / `REMOTE_ACK` | Để trôi qua mốc `330 s` (`SMS #2`), sau đó từ điện thoại người thân nhắn trả lời `"ACK"` (hoặc bấm `PB1`) ở giây `400` | `SMS #2` phát đúng `t0 + 330 000 ms ± 5 ms`; ngay khi nhận `"ACK"`, còi/LED tắt và **không phát `SMS #3, #4`** |
| **`TC-06`** | Hiệu chuẩn chống rung nút `PB1` | Nhấn nhả nút `PB1` 100 lần, đo độ rộng chuỗi gai rung cơ khí trên Oscilloscope | `T_DEB (20 ms)` lớn hơn thời gian rung cực đại đo được; 100 lần nhấn ghi nhận đúng 100 sự kiện |
| **`TC-07`** | Độ bền `CRC-8` & Phục hồi trượt bit `SPI1` | Bơm các khung lỗi 1–3 bit và chèn xung nhiễu giả vào `SCK` trước khi kéo `PA4 (NSS)` lên cao | 100% khung lỗi bị loại bỏ; nhờ ngắt `EXTI4` trên `PA4`, **khung hợp lệ ngay sau khung nhiễu được nhận đúng 100%** |
| **`TC-08`** | `NFR-01` & Không chặn `IWDG` khi rút cáp Jetson / rút anten SIM | 1) Rút cáp SPI của Jetson ở giây thứ 10 của `ALERT`;<br>2) Tháo anten SIM để ép `AT+CMGS` timeout 15 s × 3 lần | 1) Đèn `PC13` sáng sau `T_HB (1 s)`, nhưng STM32 vẫn gửi `SMS #1` đúng giây 30;<br>2) Trong suốt 45 s retry SIM, **`IWDG` không bị reset chip lần nào** |
| **`TC-09`** | Độ sụt áp nguồn xung `2 A` của Module SIM | Kẹp Oscilloscope chế độ Single Trigger vào chân `VBAT` của Module SIM và chân `3,3 V` của STM32 lúc gửi SMS | `VBAT` của SIM không tụt dưới **`3,4 V`**; đường `3,3 V` của STM32 dao động `< 50 mV` |
| **`TC-10`** | Chống báo giả khi nằm ngủ / cúi nhặt đồ | Thực hiện 20 lần cúi nhặt đồ, 20 lần ngồi ghế, 10 lần từ từ nằm xuống giường/sofa ngủ và 20 lần ngã giả định | Nhờ kiểm tra `FALL_IMPACT (v_y)` + `T_LIE`, các động tác cúi nhặt đồ và từ từ nằm ngủ **0% báo giả** |

---

## 8. Các giả định và quyết định thiết kế đã chốt

1. **Tổng số tin nhắn SMS tối đa trong 1 sự cố (`N_SMS_TOTAL = 4`):** Diễn giải mệnh đề *"nhắc lại mỗi 300 s, tối đa 3 lần"* là **1 tin SMS báo động gốc (ở `t0 + 30 s`) + tối đa 3 tin SMS nhắc lại (ở `330 s, 630 s, 930 s`)**. Nếu giảng viên yêu cầu tổng số tin tính cả tin gốc là 3 thì chỉ cần đổi hằng số `#define N_SMS_TOTAL (3U)` trong file header.
2. **Hành vi tại trạng thái `EXHAUSTED` (sau `930 s`):** Dừng gửi SMS để bảo vệ tài khoản SIM, giữ LED đỏ nháy `2 Hz` và chuyển còi sang **bíp thưa (`1 xung 150 ms / 5 s`)** để duy trì khả năng cầu cứu tại chỗ cho tới khi có người tiếp cận.
3. **Khôi phục sau mất điện:** Vì `STM32F103` không gắn EEPROM ngoài và không ghi Flash mỗi giây để tránh mòn chu kỳ ghi (`10 000 cycles`), nếu mất điện toàn hệ thống rồi có điện lại mà nạn nhân vẫn đang nằm trên sàn, `Jetson` sau khi khởi động lại sẽ thấy người nằm bất động đủ `T_LIE` và phát lại `FALL_CONFIRMED` để kích hoạt lại chu trình cảnh báo.

---

## 9. Tài liệu tham chiếu kỹ thuật

1. **STMicroelectronics – `STM32F103x8 / STM32F103xB Datasheet (DS5319)` & `Reference Manual (RM0008)`:** Xác minh `SYSCLK 72 MHz`, `SPI1 18 Mbit/s`, công thức `USARTDIV`, dải `LSI 30–60 kHz` của `IWDG` và dòng tối đa `25 mA/GPIO`.
2. **Milesight – `8-CH AI Box BX108-A Official Datasheet`:** Trang chủ sản phẩm [Milesight AI Box BX108-A](https://www.milesight.com/security/product/ai-box/bx108-a) & bản PDF đối chứng cục bộ `refs/datasheets/03_Milesight_BX108A_AI_Box_Datasheet_en.pdf` *(xác minh `8-CH RTSP/ONVIF`, `Behavioral Alarm: Fall Detection`, `4 × Alarm In / 4 × Alarm Out`, chuẩn lắp đặt `cao 2,8–3,0 m, nghiêng 15°–20°, xa 3–10 m`, nguồn `12V / 3.33A`, `-30°C ~ +70°C`)*.
3. **AltumView – `Sentinare Use-Case & Configuration Guide`:** Trang chủ sản phẩm [AltumView Sentinare](https://www.altumview.com/) & bản PDF đối chứng cục bộ `refs/datasheets/04a_AltumView_Sentinare_Use_Case_Configuration_Guide.pdf` *(xác minh cơ chế `30-Second Delay Fall Alert` tự hủy báo động giả khi người ngã tự đứng dậy trong 30 giây)*.
4. **SIMCom & Quectel – `A7670C / A7680C / EC200U-CN Hardware Design & 3GPP AT Command Manual`:** Xác minh dải áp nguồn (`VBAT 3,4 – 4,2 V` / `VIN 5 V`), dòng xung đỉnh `2,0 A`, mức áp logic `UART 1,8 V / 3,3 V`, lựa chọn biến thể hỗ trợ `VoLTE` và tập lệnh chuẩn `AT+CMGF=1`, `AT+CMGS`, `AT+CNMI`, `AT+CLIP`.
5. **NVIDIA / Texas Instruments – `Jetson 40-Pin Expansion Header Application Note & TI TXB0108 Datasheet`:** Xác minh yêu cầu trở kéo ngoài `> 50 kΩ` trên các chân `SPI` đi qua IC chuyển mức tự động `TXB0108`.
