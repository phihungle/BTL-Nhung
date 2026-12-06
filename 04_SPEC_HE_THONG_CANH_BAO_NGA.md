# Đặc tả Kỹ thuật Hệ thống Cảnh báo Té ngã 1 Camera (`Jetson Nano + STM32F103`)

> **Tóm tắt:** Thiết bị cảnh báo té ngã lắp trong phòng người cao tuổi hoặc người bệnh, tận dụng 1 camera IP sẵn có truyền qua mạng LAN nội bộ. **NVIDIA Jetson Nano 4GB** xử lý hình ảnh để xác nhận ca ngã nằm bất động; **STM32F103C8T6 Bluepill** đảm nhiệm toàn bộ đồng hồ thời gian thực, kích còi/đèn tại chỗ, nhận nút bấm hủy và điều khiển **Module SIM 4G LTE Cat.1** gửi tin nhắn SMS cứu hộ trực tiếp cho người thân không cần Internet.

---

## 1. Bài toán, Phần cứng Sẵn có & Cơ sở Kế thừa từ Khảo sát

### 1.1. Tóm tắt luồng 5 bước của đề bài

Hệ thống phục vụ kịch bản giám sát 1 phòng sinh hoạt bằng 1 camera IP, đi theo đúng 5 bước khép kín:

1. **Phát hiện ngã nằm bất động:** Camera ghi hình phòng; khối AI xác nhận ngã khi có người chuyển từ đứng/ngồi sang ngã và nằm bất động liên tục trong khoảng `T_LIE` (`2,0 – 5,0 s`, mặc định `2,1 s`) ngoài vùng giường ngủ.
2. **Báo động tại chỗ:** Ngay khi nhận tín hiệu ngã, vi điều khiển bật còi bíp kép (`4 kHz`) và nháy LED đỏ (`2 Hz`) để cảnh báo người xung quanh và báo cho nạn nhân biết thiết bị đã kích hoạt.
3. **Cửa sổ chờ `30 giây` tự hủy báo giả:** Trong `30 s` đầu, nếu người ngã tự đứng dậy đi lại bình thường hoặc có người nhấn nút cứng tại phòng, hệ thống tắt ngay còi/LED và **không gửi SMS**.
4. **Gửi tin nhắn `SMS #1` sau `30 giây`:** Nếu hết `30 s` mà tình trạng không thay đổi, vi điều khiển tự động điều khiển Module SIM 4G gửi tin nhắn báo nguy tới số điện thoại người thân.
5. **Nhắc lại mỗi `300 giây` & Dừng khi xác nhận `ACK`:** Nếu chưa có phản hồi, hệ thống gửi nhắc lại sau mỗi `300 s` (`t0 + 330 s`, `t0 + 630 s`, `t0 + 930 s`, tối đa `3 lần nhắc` = tổng `4 tin SMS`). Quá trình báo động và nhắc tin dừng ngay lập tức khi có người nhấn nút tại phòng, người thân nhắn tin trả lời `"ACK"`, hoặc camera xác nhận người ngã đã tự đứng dậy.

*(Các tính năng nhận diện khuôn mặt và cử chỉ tay thuộc phạm vi mở rộng sau khi hoàn thiện 5 bước cốt lõi trên).*

### 1.2. Danh mục Phần cứng Thực tế của Nhóm

Thiết kế của tài liệu này được xây dựng trực tiếp từ bộ thiết bị thực tế nhóm đang có trong tay và danh mục linh kiện dự toán:

| Khối chức năng | Phần cứng thực tế của nhóm | Thông số chính liên quan trực tiếp đến thiết kế |
| :--- | :--- | :--- |
| **Camera IP sẵn có** | **`EZVIZ C6N Pro 2K 3MP`** | Xuất luồng phụ `RTSP H.264 / H.265` tỷ lệ `16:9` qua mạng LAN nội bộ, có hồng ngoại đêm `IR 850 nm`. Bắt buộc tắt chế độ tự xoay theo người (*Auto-Tracking*) trên App để cố định góc nhìn. |
| **Kit xử lý AI biên** | **`NVIDIA Jetson Nano 4GB`** | Hệ điều hành `L4T R32.7.5 (JetPack 4.6.5)`, `Python 3.6.9`, `OpenCV 4.1.1 (GStreamer: YES)`, `TensorRT 8.2.1`, sẵn giao tiếp `/dev/spidev0.0` mức logic `3,3 V` qua đệm `TXB0108`. |
| **Vi điều khiển thời gian thực** | **`STM32F103C8T6 Bluepill`** | Lõi `ARM Cortex-M3 72 MHz`, `64 KB Flash`, `20 KB SRAM`, mức áp logic `3,3 V` đồng mức với Jetson, hỗ trợ `SPI1`, `USART1`, `TIM2/TIM4`, `IWDG`. |
| **Khối viễn thông 4G** | **Module SIM 4G LTE Cat.1** (`A7670C` / `A7680C` / `EC200U-CN`) + **Nguồn Buck `LM2596S`** | Dùng chung tập lệnh AT chuẩn 3GPP (`AT+CMGF=1`, `AT+CMGS`, `+CMT:`) qua `USART1 9600 bps`. Cấp nguồn từ mạch hạ áp riêng dòng đỉnh **`>= 2,0 A`** kèm tụ lọc `1000 µF + 100 nF`. |
| **Cảnh báo & Tương tác tại chỗ** | **Còi thụ động `4 kHz`**, **LED đỏ `5 mm`**, **Nút `PB1`**, **LED bo `PC13`** | Còi lái qua Transistor NPN (`S8050 / 2N2222`) nối `PB6`; LED đỏ qua trở `150 Ω` nối `PB0`; nút nhấn hủy `LOCAL_ACK` nối `PB1` xuống `GND`; LED `PC13` báo lỗi mất kết nối/SIM. |

### 1.3. Cơ sở Kế thừa từ Khảo sát Sản phẩm (`01`) & Bài báo / GitHub (`02`)

- **Từ khảo sát sản phẩm ([01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx](./01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx)):**
  - *Kế thừa từ Milesight AI Box `BX108-A`:* Mô hình hộp xử lý biên nhận luồng `RTSP` từ camera IP phổ thông, lọc vùng đa giác `ROI` và chuẩn lắp đặt camera (độ cao `2,3 – 3,0 m`, khuyến nghị `2,8 – 3,0 m`, góc nghiêng xuống `15° – 30°`, khoảng cách giám sát `3 – 8 m`). Nhóm bổ sung Còi/LED gắn sẵn và Module SIM 4G để khắc phục việc Milesight phải nối còi rời và phụ thuộc máy tính trực `VMS`.
  - *Kế thừa từ AltumView Sentinare:* Cơ chế cửa sổ chờ `30 giây` trước khi gửi cảnh báo ra ngoài nhằm loại bỏ báo động giả khi trượt ngã nhẹ tự đứng dậy.
- **Từ khảo sát bài báo & kho mã nguồn ([02_SURVEY_BAI_BAO_VA_GITHUB_TRONG_TAM.xlsx](./02_SURVEY_BAI_BAO_VA_GITHUB_TRONG_TAM.xlsx)):**
  - *Nhánh AI (`G01 ultralytics/ultralytics`, `G02 AwaisShah75`, `G03 Varuni08` — `COMBO-01..03`):* Kế thừa trích xuất 17 khớp `YOLOv8n-Pose` + theo dõi đa người `ByteTrack`, đặc trưng vận tốc rơi chuẩn hóa và góc cột sống; khắc phục tốc độ CPU chậm (`7,6 FPS` của `G03`) bằng `TensorRT FP16` trên Jetson Nano và bổ sung vùng loại trừ giường ngủ (`Bed ROI`) cùng `1D-TCN` thuần NumPy.
  - *Nhánh Nhúng (`G04 MaJerle/lwcell`, `G05 nimaltd/atc`, `G06 STMicroelectronics/STM32CubeF1` — `COMBO-04..05`):* Kế thừa cấu hình chuẩn ngoại vi `SPI1 / TIM / IWDG` của ST (`G06`), mẫu kiến trúc Ring Buffer + bộ phân tích tập lệnh AT 3GPP (`G04`) và parser AT gọn nhẹ cho STM32 (`G05`); rút gọn thành `Ring Buffer 256 B` + máy trạng thái con `AT_SMS_SubFSM` chạy theo tick `1 ms` để không bao giờ chặn Watchdog.

### 1.4. Các điểm giản lược có chủ đích để mạch và phần mềm gọn, dễ thi công

So với các bản nháp ban đầu, nhóm chủ động lược bỏ 4 hạng mục rườm rà không thuộc yêu cầu bắt buộc của đề bài để rút gọn phần cứng, dễ viết code trên `STM32CubeIDE` và loại bỏ hoàn toàn xung đột thời gian:

1. **Giữ đúng 2 kênh xác nhận `ACK` đơn giản và ổn định:** Nút bấm vật lý `PB1` tại phòng và tin nhắn SMS trả lời `"ACK"` từ người thân. Bỏ cơ chế nhận cuộc gọi nhỡ từ xa để không phụ thuộc phiên bản firmware hỗ trợ thoại VoLTE của từng mã Module SIM.
2. **Rút gọn máy trạng thái STM32 còn đúng 3 trạng thái (`IDLE`, `WAIT_30S`, `ALARM_SMS`):** Bỏ tính năng gửi thêm tin nhắn thu hồi sau khi người ngã tự đứng dậy, bỏ trạng thái riêng sau khi hết lượt nhắc và bỏ mạch Transistor kích reset cứng chân nguồn Module SIM.
3. **Đơn giản hóa giao thức `SPI1` 6-byte:** Bỏ lệnh tự kiểm tra còi từ xa và bỏ cơ chế bắt tay đếm số thứ tự 2 nhịp phức tạp; STM32 chỉ kiểm tra `CRC-8` từng khung đến và phản hồi trực tiếp trạng thái hiện tại (`STATE`, `FLAGS`) về Jetson.
4. **Áp dụng 5 quy tắc viết C nhúng an toàn tương thích `STM32CubeIDE HAL`:** Thay vì ép công cụ kiểm tra quy chuẩn công nghiệp quá chặt gây vướng vào mã nguồn thư viện HAL sinh tự động, nhóm chốt 5 quy tắc thực tế dễ kiểm soát bằng cờ biên dịch `-Wall -Wextra`.

---

## 2. Chỉ tiêu Kỹ thuật Hệ thống

### 2.1. Chỉ tiêu Chức năng (`FR-01` .. `FR-05`)

5 yêu cầu chức năng ánh xạ 1–1 với 5 bước của đề bài:

| Mã | Bước trong luồng | Mô tả yêu cầu chức năng | Điều kiện nghiệm thu |
| :---: | :--- | :--- | :--- |
| **`FR-01`** | **1. Camera phát hiện ngã & nằm bất động** | Jetson phân tích luồng `RTSP` từ camera IP, phát lệnh `FALL_CONFIRMED (0x10)` khi có người chuyển qua pha sập rơi sang nằm bất động liên tục đủ `T_LIE` ngoài vùng giường ngủ (`Bed ROI`). | `T_LIE` cấu hình được trong `2,0 – 5,0 s` (mặc định `2,1 s`); không báo giả khi đi lại, cúi nhặt đồ hoặc nằm trên vùng giường đã khoanh. |
| **`FR-02`** | **2. Bật còi bíp kép & LED đỏ tại chỗ** | Khi đang ở `IDLE` và nhận lệnh `FALL_CONFIRMED` hợp lệ qua `SPI1`, STM32 chuyển sang `WAIT_30S`, lập tức bật còi piezo `4 kHz` và đèn LED đỏ `2 Hz`. | Còi phát nhịp bíp kép (`150 ms` kêu – `100 ms` nghỉ – `150 ms` kêu – `700 ms` nghỉ, chu kỳ `1,1 s`); LED đỏ nháy đều `2 Hz` (`250 ms` sáng / `250 ms` tắt). |
| **`FR-03`** | **3. Cửa sổ chờ `30 giây` tự hủy báo giả** | Trong `30 s` đầu kể từ mốc xác nhận `t0`, nếu không còn người nào nằm ngã (`PERSON_UP`) hoặc có người nhấn nút cứng `PB1` (`LOCAL_ACK`), STM32 lập tức tắt còi, tắt LED đỏ và quay về `IDLE`. | Tắt báo động ngay trong cửa sổ `30 s` và **`0` tin nhắn SMS** được gửi ra ngoài. Để tính `PERSON_UP`, người ngã phải đứng/đi lại liên tục đủ `T_UP = 1,0 s`. |
| **`FR-04`** | **4. Hết `30 giây` tự động gửi `SMS #1`** | Khi đủ `30 s` từ mốc `t0` mà chưa có `PERSON_UP` hoặc `PB1`, STM32 chuyển sang `ALARM_SMS`, giữ nguyên còi/LED và điều khiển Module SIM 4G gửi `SMS #1` tới số điện thoại người thân. | Nội dung tin nhắn `<= 160` ký tự không dấu (`1 SMS` chuẩn GSM-7). Nếu mạng lỗi hoặc quá hạn `15 s`, tự thử lại tối đa `2 lần` (tổng tối đa `3 lần phát/tin`). |
| **`FR-05`** | **5. Nhắc lại mỗi `300 giây` & Dừng khi có `ACK`** | Trong trạng thái `ALARM_SMS`, nếu chưa được xác nhận, STM32 tiếp tục gửi nhắc tại `t0 + 330 s` (`SMS #2`), `t0 + 630 s` (`SMS #3`) và `t0 + 930 s` (`SMS #4`). Sau tin thứ 4 dừng gửi thêm SMS nhưng vẫn giữ còi + LED tại phòng. | Dừng toàn bộ còi, LED và hủy mọi tin nhắn còn lại, quay về `IDLE` ngay khi xảy ra 1 trong 3 sự kiện: nhấn nút `PB1`, điện thoại người thân nhắn trả lời `"ACK"`, hoặc Jetson báo `PERSON_UP`. |

### 2.2. Chỉ tiêu Phi chức năng (`NFR-01` .. `NFR-06`)

Các chỉ tiêu hiệu năng, độ trễ, độ tin cậy và vận hành được khóa thống nhất dung sai giữa khối AI và khối Nhúng:

| Mã | Nhóm chỉ tiêu | Yêu cầu cụ thể | Ngưỡng định lượng & Cách kiểm chứng |
| :---: | :--- | :--- | :--- |
| **`NFR-01`** | **Hiệu năng AI thời gian thực** | Pipeline thu hình `RTSP` + suy luận 17 khớp + theo dõi đa người + kiểm tra động học phải chạy ổn định trên `Jetson Nano 4GB` (chế độ nguồn `10W MAXN`). | Tốc độ xử lý đạt **`>= 15 FPS`** liên tục (`chu kỳ <= 66,7 ms/khung`); tổng RAM toàn hệ thống chiếm dụng **`< 2,5 GB / 4,0 GB`**. |
| **`NFR-02`** | **Độ trễ phản ứng & Dung sai thời gian** | Tách bạch rõ thời gian xử lý bên trong MCU với chu kỳ gửi khung SPI của Jetson và thời gian truyền sóng di động để không mâu thuẫn khi đo kiểm. | • Bật còi/LED: **`<= 5 ms` tại STM32** (từ lúc kết thúc khung SPI `FALL_CONFIRMED`) và **`< 100 ms` toàn tuyến** (sau khi đủ `T_LIE`).<br>• Tắt còi/LED: **`<= 30 ms`** sau khi nhấn `PB1` (gồm `20 ms` chống rung); **`< 100 ms`** sau khi Jetson xác nhận đủ `T_UP = 1,0 s`.<br>• Mốc phát chuỗi AT gửi `SMS #1`: **`t0 + 30,0 s ± 1,0 s`**; các lần nhắc tại **`t0 + 330 s, 630 s, 930 s ± 2,0 s`** *(thời điểm điện thoại nhận tin phụ thuộc nhà mạng, thường `3–10 s`)*. |
| **`NFR-03`** | **Độ tin cậy giao tiếp `SPI1`** | Bảo vệ dữ liệu truyền giữa `Jetson` và `STM32` trước nhiễu điện từ, tự căn lại khung khi trượt xung clock và tự đồng bộ lại trạng thái khi mất gói. | Mã kiểm tra `CRC-8 (0x07)` loại bỏ **100% lỗi `1–3 bit`**; ngắt sườn lên `PA4 (NSS)` khôi phục thẳng hàng khung kế tiếp; đồng bộ vòng kín qua `MISO` tự phục hồi trong `<= 3` khung (`~200 ms`). |
| **`NFR-04`** | **Thực thi không chặn & Chống treo MCU** | Mọi tác vụ trên `STM32F103` (còi, LED, nút bấm, gửi/nhận AT lệnh SIM) phải chạy không chặn theo tick `1 ms` để không bao giờ làm tràn bộ giám sát `IWDG`. | Thời gian xử lý mỗi vòng `while(1)` **`< 10 ms`**; không gọi `HAL_Delay()` trong vòng lặp chính; `IWDG (~1,0 s)` được nạp tươi liên tục ngay cả khi chờ phản hồi mạng 4G `15 s`. |
| **`NFR-05`** | **An toàn độc lập (`Fail-Safe`) & Nguồn riêng** | Đứt dây SPI hoặc treo Jetson trong lúc đang báo động không được làm hủy tiến trình đếm giờ và gửi SMS; xung dòng phát sóng 4G không được làm sụt áp reset STM32. | Mất khung SPI từ Jetson quá `1,0 s` (`15 khung`) -> bật cờ `FAULT_HB` và sáng đèn `PC13`, nhưng STM32 vẫn tự đếm gửi đủ SMS. Nhánh nguồn `LM2596S >= 2,0 A` tách riêng đường `3,3 V` của STM32. |
| **`NFR-06`** | **Bảo mật riêng tư & Chế độ `DEMO_MODE`** | Xử lý video hoàn toàn nội bộ trong mạng LAN, không đẩy hình ảnh phòng ngủ lên Cloud và vẫn gửi được SMS khi đứt Internet gia đình. | Hỗ trợ hằng số biên dịch `#define DEMO_MODE` rút ngắn cửa sổ chờ `30 s -> 10 s` và chu kỳ nhắc `300 s -> 30 s` để kiểm thử nhanh khi bảo vệ môn học *(mặc định bản chạy thật là `30 s / 300 s`)*. |

---

## 3. Kiến trúc Phân vai & Trục thời gian Hoạt động

### 3.1. Sơ đồ khối phân tách trách nhiệm

Jetson chỉ phụ trách thị giác máy tính và gửi trạng thái (`FALL_CONFIRMED`, `PERSON_UP`, `HEARTBEAT 15 Hz`). Toàn bộ đồng hồ đếm `30 s` và `300 s × 3`, điều khiển còi/LED, nút bấm và Module SIM 4G nằm độc lập trên `STM32F103`.

```mermaid
flowchart TD
    CAM["Camera IP EZVIZ C6N Pro 2K\n(RTSP H.264/H.265 16:9 qua LAN)"] -->|"RTSP / TCP"| JET["NVIDIA Jetson Nano 4GB (Nhánh AI)\nGStreamer NVDEC -> YOLOv8n-Pose FP16\nByteTrack + Động học T_LIE & 1D-TCN"]
    JET <-->|"SPI1 1 MHz (Mode 0, 15 Hz)\nKhung 6-byte CRC-8 (PA4..PA7)"| STM["STM32F103C8T6 Bluepill (Nhánh Nhúng)\nAlert_FSM 3 trạng thái + AT_SMS_SubFSM\nTick 1 ms (TIM2), IWDG ~1 s"]
    STM -->|"PWM 4 kHz (PB6 -> NPN)"| BUZ["Còi Piezo Thụ động\n(Bíp kép 1,1 s)"]
    STM -->|"GPIO Output (PB0 -> 150 Ohm)"| LED["LED Đỏ Cảnh báo\n(Nháy 2 Hz)"]
    STM -->|"GPIO Output (PC13)"| ERR["LED Bo Bluepill\n(Báo lỗi SPI / SIM)"]
    BTN["Nút nhấn LOCAL_ACK (PB1)\n(Chống rung 20 ms)"] -->|"Hủy tại chỗ"| STM
    STM <-->|"USART1 9600 bps (PA9/PA10)\nRing Buffer 256 B"| SIM["Module SIM 4G LTE Cat.1\n(A7670C / A7680C / EC200U)\nNguồn Buck LM2596S >= 2 A"]
    SIM <-->|"Gửi SMS báo nguy / nhắc lại\n& Nhận SMS 'ACK'"| REL["Điện thoại Người thân"]
```

### 3.2. Trục thời gian thống nhất cho 3 kịch bản vận hành

```mermaid
sequenceDiagram
    participant AI as Jetson Nano (AI 15 FPS)
    participant MCU as STM32F103 (Tick 1 ms)
    participant SIM as Module SIM 4G
    participant USER as Người thân / Nút PB1

    Note over AI,USER: Kịch bản 1: Trượt ngã nhẹ, tự đứng dậy trong 30 s (0 tốn SMS)
    AI->>MCU: t0 = 0 s (sau T_LIE = 2,1 s): FALL_CONFIRMED (0x10)
    MCU->>MCU: Vào WAIT_30S -> Bật Còi 4 kHz + LED 2 Hz (<= 5 ms)
    AI->>MCU: t = 12 s (đứng dậy đủ T_UP = 1 s): PERSON_UP (0x11)
    MCU->>MCU: Tắt Còi + LED ngay, về IDLE (không gửi SMS)

    Note over AI,USER: Kịch bản 2: Ngã bất tỉnh -> Gửi SMS #1, nhắc #2 -> Dừng khi nhận "ACK"
    AI->>MCU: t0 = 0 s: FALL_CONFIRMED (0x10)
    MCU->>MCU: Vào WAIT_30S -> Bật Còi + LED
    MCU->>SIM: t = 30 s ± 1 s: Sang ALARM_SMS, phát chuỗi AT gửi SMS #1
    SIM->>USER: Tin nhắn SMS #1 tới điện thoại (~3–10 s theo nhà mạng)
    MCU->>SIM: t = 330 s ± 2 s: Chưa có ACK -> Gửi SMS #2 (nhắc lần 1)
    SIM->>USER: Tin nhắn SMS #2 tới điện thoại
    USER->>SIM: t = 380 s: Người thân nhắn trả lời "ACK" (hoặc bấm nút PB1)
    SIM->>MCU: Đẩy URC "+CMT:" chứa "ACK" vào Ring Buffer USART1
    MCU->>MCU: Tắt Còi + LED, về IDLE, bật cờ MISO ACK_RECEIVED (0x04)
    MCU-->>AI: MISO (STATE=0, FLAGS|=0x04) -> Jetson khóa không kích lại còi

    Note over AI,USER: Kịch bản 3: Đứt dây SPI ở giây thứ 10 (Fail-Safe độc lập)
    AI->>MCU: t0 = 0 s: FALL_CONFIRMED (0x10) -> Vào WAIT_30S
    Note right of AI: t = 10 s: Tuột cáp SPI hoặc Jetson bị treo
    MCU->>MCU: t = 11 s: Mất Heartbeat > 1 s -> Sáng LED lỗi PC13, vẫn đếm TIM2
    MCU->>SIM: t = 30 s ± 1 s: Vẫn tự động sang ALARM_SMS và gửi SMS #1 bình thường
```

---

## 4. Giao thức `SPI1` Đơn giản hóa (`Jetson Nano ↔ STM32F103`)

`Jetson Nano` đóng vai trò **SPI Master** (`/dev/spidev0.0`), truyền cố định **1 khung 6-byte mỗi khung hình (`15 Hz`, chu kỳ `66,7 ms`)** ở xung nhịp **`SCK = 1 MHz`**, **`SPI Mode 0 (CPOL = 0, CPHA = 0)`**, **`MSB First`**. Mỗi khung chỉ mất `48 µs` trên dây (`0,072%` băng thông kênh) và kiêm luôn vai trò tín hiệu `Heartbeat`.

### 4.1. Cấu trúc khung 6-byte song công (`Full-Duplex`)

| Byte | Chiều `Jetson → STM32 (MOSI)` | Chiều `STM32 → Jetson (MISO)` |
| :---: | :--- | :--- |
| **`0`** | `0xA5` (`SOF_MOSI` — byte đầu khung) | `0x5A` (`SOF_MISO` — byte đầu khung) |
| **`1`** | `CMD` *(Mã lệnh: `0x01`, `0x10`, `0x11`)* | `STATE` *(Trạng thái `Alert_FSM`: `0 = IDLE`, `1 = WAIT_30S`, `2 = ALARM_SMS`)* |
| **`2`** | `ARG` *(Tham số kèm theo lệnh)* | `FLAGS`: `b0 (0x01) = SIM_OK`, `b1 (0x02) = SMS_BUSY`, `b2 (0x04) = ACK_RECEIVED`, `b3 (0x08) = FAULT_HB`, `b4..b7 = n_sms_sent (0..4)` |
| **`3`** | `SEQ` *(Bộ đếm `0..255` tăng bên Jetson để tiện soi Logic Analyzer)* | `0x00` *(Byte dự phòng cố định bằng `0`, STM32 không phải xử lý số thứ tự)* |
| **`4`** | `CRC-8` của `Byte[0..3]` *(Đa thức `0x07`, giá trị đầu `0x00`)* | `CRC-8` của `Byte[0..3]` *(Đa thức `0x07`, giá trị đầu `0x00`)* |
| **`5`** | `0x5A` (`EOF_MOSI` — byte cuối khung) | `0xA5` (`EOF_MISO` — byte cuối khung) |

*(Vector kiểm thử chuẩn cho hàm tính `CRC-8`: `crc8("123456789") = 0xF4`)*

### 4.2. Tập 3 mã lệnh `CMD`

| Mã `CMD` | Tên lệnh | Ý nghĩa tham số `ARG` | Hành vi phía `STM32F103` |
| :---: | :--- | :--- | :--- |
| **`0x01`** | `HEARTBEAT` | `0`: Phòng trống; `1`: Bình thường; `2`: Đang có người nằm | Xóa bộ đếm mất kết nối (`FAULT_HB = 0`). Nếu đang ở `IDLE` và `ARG != 2`, tự xóa cờ `ACK_RECEIVED`. |
| **`0x10`** | `FALL_CONFIRMED` | `1..15`: Số người hiện đang ở trạng thái ngã xác nhận | Nếu đang ở `IDLE` -> lưu `t0 = g_tick_ms`, đặt `n_sms = 0`, xóa `ACK_RECEIVED`, sang `WAIT_30S`. Nếu đã ở `WAIT_30S`/`ALARM_SMS` -> bỏ qua (giữ nguyên mốc `t0`). |
| **`0x11`** | `PERSON_UP` | `0` *(Chỉ gửi khi số người ngã trong phòng `N_fallen == 0`)* | Tắt còi, tắt LED đỏ, hủy lệnh SMS đang chờ (nếu có), xóa `ACK_RECEIVED` và đưa `Alert_FSM` về `IDLE`. |

### 4.3. Đồng bộ khung & Đối soát trạng thái vòng kín

1. **Chống trượt bit bằng sườn lên `PA4 (NSS)` trên STM32:** Trong lúc `PA4` ở mức thấp, ngắt `SPI1 RXNE` nhận từng byte vào `rx_buf[0..5]`. Ngay khi Jetson kéo `PA4` lên cao kết thúc khung, ngắt `EXTI4` kiểm tra: nếu `rx_idx == 6` và đúng `SOF (0xA5)`, `EOF (0x5A)`, `CRC-8` thì cập nhật lệnh cho `Alert_FSM` và nạp sẵn 6 byte `tx_buf` tiếp theo; nếu `rx_idx != 6` (do gai nhiễu trên dây `SCK`), lập tức đặt lại `rx_idx = 0` và reset ngoại vi `SPI1` (`SPE = 0 -> 1`) để khung kế tiếp thẳng hàng trở lại.
2. **Đồng bộ trạng thái vòng kín phía Jetson:** Jetson đọc trực tiếp `STATE` và cờ `ACK_RECEIVED (0x04)` từ khung `MISO` trả về:
   - Nếu đang có ca ngã thật (`has_active_fall == True`), chưa có `ACK`, mà `MISO` báo `STATE == 0` (hoặc lỗi CRC) liên tiếp `>= 2` khung (do khung `0x10` vừa gửi bị nhiễu hoặc STM32 vừa bị khởi động lại), Jetson tự động gửi lại lệnh `0x10`. Tương tự, nếu mọi người đã đứng dậy (`has_active_fall == False`) mà STM32 vẫn báo `STATE > 0` liên tiếp `>= 2` khung, Jetson tự gửi lại `0x11`.
   - Khi người nhà nhấn `PB1` hoặc nhắn `"ACK"`, STM32 về `STATE = 0` và giữ cờ `ACK_RECEIVED = 1 (0x04)` -> Jetson chốt khóa không gửi lại `0x10` trong lúc người nhà đang đỡ nạn nhân dậy. Khi không còn ai nằm trên sàn (`PERSON_UP` hoặc `HEARTBEAT` có `ARG != 2`), cả hai bên tự xóa cờ để sẵn sàng cho lần giám sát mới.

---

## 5. Thiết kế Khối AI Thị giác trên `NVIDIA Jetson Nano 4GB`

Khối AI được thiết kế vừa khít tài nguyên phần cứng `Jetson Nano 4GB` (`JetPack 4.6.5`, `Python 3.6.9`, `TensorRT 8.2.1`) và không chạy PyTorch khi triển khai trực tiếp trên kit để tiết kiệm RAM.

### 5.1. Chuỗi 4 khâu xử lý trực tuyến

| Khâu | Công nghệ & Thông số thực thi | Cơ chế kỹ thuật & Lý do thiết kế |
| :--- | :--- | :--- |
| **1. Thu hình & Tiền xử lý** | `RTSP TCP` luồng phụ `16:9` (`640×360 @ 15 FPS`), giải mã cứng `GStreamer nvv4l2decoder (H.264 / H.265)`. | Giữ nguyên tỷ lệ `16:9` của `EZVIZ C6N Pro 2K` để không làm méo tỷ lệ hộp bao `W/H`. Tích hợp giám sát ảnh hồng ngoại đêm (`IR 850 nm`, tự hạ ngưỡng bắt người khi phòng tối) và bộ lọc quang lưu `CameraEgoMotionGuard` chặn báo giả nếu mô-tơ PTZ vô tình bị xoay. |
| **2. Ước lượng 17 khớp & Theo dõi đa người** | `YOLOv8n-Pose` xuất chuẩn `ONNX Opset-12 / IR-7` biên dịch sang `TensorRT 8.2.1 FP16` (`~22–30 FPS`) + `ByteTrack 2 tầng` & lọc Kalman 17 khớp. | Tách `Track ID` và hàng đợi lịch sử tư thế độc lập cho từng người trong phòng. Toàn bộ tầng tracking và hậu xử lý chạy thuần `NumPy` (giới hạn bộ nhớ tối đa `64 track` theo cơ chế LRU để chạy 24/7 không rò RAM). |
| **3. Xác nhận ngã (`FALL_CONFIRMED`)** | Kiểm tra đa tầng ngoài vùng giường ngủ (`Bed Exclusion ROI` tọa độ chuẩn hóa `[0..1]`): Pha rơi + Tư thế nằm + `1D-TCN` thuần `NumPy` (`37,6 KB`) + Bất động `T_LIE`. | Một `Track ID` được xác nhận ngã khi:<br>1) **Pha sập trọng tâm:** Vận tốc hạ thân trên chuẩn hóa $v_y > 0,85\text{ lần chiều cao/s}$ hoặc tốc độ đổ góc cột sống $\omega > 110^\circ/\text{s}$ (kèm nhánh bắt ngã khuỵu chậm do tụt huyết áp và ngã khuất sau bàn trà).<br>2) **Tư thế nằm & Phủ quyết ngồi thẳng:** Góc trục Vai–Hông $\theta_{\text{torso}} > 60^\circ$ và tỷ lệ hộp bao $W/H > 1,15$. Tự động **phủ quyết báo giả nếu lưng vẫn thẳng ($\theta_{\text{torso}} \le 36^\circ$)** khi bàn trà hoặc mép dưới khung hình che mất chân.<br>3) **Bất động liên tục `T_LIE`:** Năng lượng dịch chuyển khớp $E_{\text{motion}} < 0,030$ (có dung sai cựa quậy nhẹ do đau) kéo dài đủ **`T_LIE = 2,1 s`** (cấu hình được trong `2,0 – 5,0 s`).<br>4) **Khôi phục sau mất điện:** Nếu hệ thống vừa khởi động lại sau sự cố điện mà thấy người đang nằm bất động trên sàn ngoài vùng giường đủ `T_LIE`, tự phát `FALL_CONFIRMED`. |
| **4. Xác nhận đứng dậy (`PERSON_UP`)** | Thoát tư thế nằm ($\theta_{\text{torso}} < 35^\circ$ và $W/H < 0,85$) liên tục trong **`T_UP = 1,0 s`** (`15 khung`). | **Quy tắc đa người:** Jetson chỉ phát `CMD = 0x11 (PERSON_UP)` sang STM32 khi **tập người đang ngã trở về rỗng (`N_fallen == 0`)**, đảm bảo người nhà bước vào phòng đứng bên cạnh không làm hủy nhầm báo động của nạn nhân. |

### 5.2. Khuyến nghị lắp đặt Camera

Kế thừa quy chuẩn lắp đặt của `Milesight` và tối ưu theo góc mở ống kính `EZVIZ C6N Pro 2K`: lắp camera ở độ cao **`2,3 – 3,0 m`** (khuyến nghị `2,8 – 3,0 m`), góc nghiêng xuống **`15° – 30°`** (tránh gắn thẳng đứng `90°` trên trần làm chồng khớp đầu–hông), khoảng cách tới khu vực sinh hoạt **`3 – 8 m`** và khoanh vùng đa giác giường ngủ (`Bed ROI`) nếu có giường trong khung hình.

---

## 6. Thiết kế Khối Nhúng trên `STM32F103C8T6` & `Module SIM 4G`

### 6.1. Cây xung nhịp, Pinout tối giản & Mạch nguồn

- **Cây xung nhịp:** Thạch anh ngoài `HSE 8 MHz × PLL 9` cho **`SYSCLK = 72 MHz`**. Bus **`APB2 = 72 MHz`** cấp xung cho `SPI1`, `USART1`, `GPIO`, `EXTI`. Bus **`APB1 = 36 MHz`** (hệ số chia `2`, nên phần cứng tự nhân `2× = 72 MHz` cho `TIM2` và `TIM4`).
- **Tương thích mức áp `3,3 V` với Jetson Nano:** Header 40 chân của Jetson Nano dùng IC dịch mức tự động `TI TXB0108` (yêu cầu trở kéo ngoài `> 50 kΩ`). Do đó các chân đầu vào SPI trên STM32 (`PA4, PA5, PA7`) **bắt buộc cấu hình `Input Floating` (tắt Pull-up/Pull-down nội `~40 kΩ`)**, dây nối SPI dài `< 15 cm` và nối chung `GND`.

| Chân STM32 | Chức năng ngoại vi | Nối tới | Ghi chú phần cứng & cấu hình CubeMX |
| :---: | :--- | :--- | :--- |
| **`PA4 / PA5 / PA6 / PA7`** | `SPI1 NSS / SCK / MISO / MOSI` *(Slave)* + **`EXTI4`** sườn lên trên `PA4` | Jetson `SPI1_CS0 / SCLK / MISO / MOSI` | `Mode 0, 8-bit, MSB First`, `1 MHz`. `PA4, PA5, PA7` đặt `Input Floating`. Ngắt `SPI1` ưu tiên `0`, ngắt `EXTI4` ưu tiên `1`. |
| **`PA9 / PA10`** | `USART1 TX / RX` (`APB2 = 72 MHz`) | Module SIM 4G `RXD / TXD` | `9600 bps 8N1` (`USARTDIV = 72 MHz / (16 × 9600) = 468,75 -> BRR = 0x1D4C`, sai số `0%`), bật ngắt `RXNE` đổ vào Ring Buffer `256 B`. |
| **`PB6`** | `TIM4_CH1 PWM` (`4 000 Hz`) | Còi piezo thụ động qua Transistor NPN (`S8050 / 2N2222` + trở cực B `1 kΩ`) | `PSC = 17`, `ARR = 999`: $72\text{ MHz} / 18 / 1000 = 4000\text{ Hz}$. Bật tiếng bằng `CCR1 = 500` (`Duty 50%`), tắt bằng `CCR1 = 0`. |
| **`PB0`** | `GPIO Output Push-Pull` | LED đỏ cảnh báo + trở hạn dòng `150 Ω` | Dòng LED `~8,7 mA` (an toàn sâu dưới giới hạn `25 mA/chân`). Nháy `2 Hz` (`250 ms` sáng / `250 ms` tắt). |
| **`PB1`** | `GPIO Input Pull-up` nội | Nút nhấn **`LOCAL_ACK`** nối xuống `GND` | Đọc trạng thái theo tick `1 ms`, lọc chống rung phần mềm `20 ms` (chỉ nhận khi giữ mức thấp liên tục đủ `20 ms`). |
| **`PC13`** | `GPIO Output` (Active-Low) | LED xanh có sẵn trên bo Bluepill | Sáng liên tục khi mất Heartbeat Jetson (`FAULT_HB = 1`); nháy nhanh khi lỗi mạng SIM (`SIM_OK = 0`). |
| **`PA13 / PA14`** | `SWDIO / SWCLK` | Mạch nạp `ST-Link V2` | Nạp firmware và gỡ lỗi trực tiếp trên `STM32CubeIDE`. |

- **Bộ định thời & Watchdog:**
  - **`TIM2` (Tick `1 ms`):** `PSC = 7199`, `ARR = 9` $\rightarrow 72\text{ MHz} / 7200 / 10 = 1000\text{ Hz}$ (`sai số 0%`), tăng biến toàn cục `volatile uint32_t g_tick_ms`.
  - **`IWDG` (`~1,0 s`):** `Prescaler = 32`, `Reload = 1249` (xung `LSI` thực tế `30–60 kHz` nên thời gian tràn là `0,67 – 1,33 s`). Được nạp tươi mỗi vòng lặp chính `< 10 ms`.
- **Thiết kế nguồn công suất cho Module SIM 4G:** Dùng mạch hạ áp xung **`LM2596S` dòng `>= 2,0 A`** cấp riêng cho Module SIM (chỉnh đúng `5,0 V` với bo Breakout có hạ áp nội hoặc `4,0 V` với chân `VBAT` trực tiếp), gắn sát chân nguồn SIM **1 tụ hóa `1000 µF` + 1 tụ gốm `100 nF`** và nối chung `GND` với Bluepill/Jetson. Không lấy nguồn SIM từ chân `3,3 V` của STM32.

### 6.2. Máy trạng thái cảnh báo `Alert_FSM` (3 Trạng thái Rõ ràng)

`Alert_FSM` cập nhật theo tick `1 ms`, hoàn toàn không chặn. Mọi mốc thời gian (`30 s`, `330 s`, `630 s`, `930 s`) đều tính trực tiếp từ gốc `t0` nên thời gian chờ nhà mạng không làm trôi chu kỳ nhắc:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> WAIT_30S: Nhận FALL_CONFIRMED (0x10)\n(Ghi t0 = now, n_sms = 0, tắt cờ ACK)
    WAIT_30S --> IDLE: Nhận PERSON_UP (0x11) hoặc bấm PB1\n(Tắt Còi + LED, 0 gửi SMS)
    WAIT_30S --> ALARM_SMS: (now - t0) >= T_WAIT_MS (30 s)\n(Đặt n_sms = 1, kích gửi SMS #1)
    ALARM_SMS --> ALARM_SMS: n_sms < 4 VÀ (now - t0) >= T_WAIT_MS + n_sms * T_REMIND_MS\n(Tăng n_sms = 2, 3, 4 -> Gửi SMS nhắc)
    ALARM_SMS --> IDLE: Bấm PB1, nhận SMS "ACK" hoặc PERSON_UP\n(Tắt Còi + LED, hủy SMS đang chờ)
```

| Mã trạng thái | Tên trạng thái | Đầu ra Còi (`PB6`) & LED (`PB0`) | Quy tắc chuyển trạng thái |
| :---: | :---: | :--- | :--- |
| **`0`** | **`IDLE`** | Còi tắt, LED đỏ tắt | Nhận `FALL_CONFIRMED (0x10)` hợp lệ -> ghi `t0 = g_tick_ms`, đặt `n_sms = 0`, xóa cờ `ACK_RECEIVED`, sang `WAIT_30S`. |
| **`1`** | **`WAIT_30S`** | Còi `4 kHz` bíp kép (`150-100-150-700 ms`) + LED đỏ `2 Hz` | • Nhận `PERSON_UP (0x11)`: tắt còi/LED, về `IDLE` (`0` SMS).<br>• Bấm nút `PB1`: bật cờ `ACK_RECEIVED (0x04)`, tắt còi/LED, về `IDLE` (`0` SMS).<br>• Đủ `(uint32_t)(now - t0) >= T_WAIT_MS` (`30 000 ms`, hoặc `10 000 ms` ở `DEMO_MODE`): đặt `n_sms = 1`, gọi `AT_SMS_SubFSM` gửi `SMS #1`, sang `ALARM_SMS`. |
| **`2`** | **`ALARM_SMS`** | Giữ Còi `4 kHz` bíp kép + LED đỏ `2 Hz` | • Kiểm tra mốc nhắc: khi `n_sms < 4` và `(uint32_t)(now - t0) >= (T_WAIT_MS + n_sms * T_REMIND_MS)` (`T_REMIND_MS = 300 000 ms`, hoặc `30 000 ms` ở `DEMO_MODE`) -> tăng `n_sms` (`2, 3, 4`) và gọi `AT_SMS_SubFSM` gửi tin nhắc.<br>• Sau tin thứ 4 (`t0 + 930 s`), dừng gửi thêm SMS mới để không spam nhưng giữ nguyên còi/LED tại chỗ.<br>• Nhận nút `PB1` hoặc SMS `"ACK"`: bật cờ `ACK_RECEIVED (0x04)`, tắt còi/LED, hủy gửi SMS đang chờ, về `IDLE`.<br>• Nhận `PERSON_UP (0x11)`: xóa cờ `ACK_RECEIVED`, tắt còi/LED, hủy gửi SMS đang chờ, về `IDLE`. |

*(Ghi chú cấu hình: Hằng số `#define N_SMS_TOTAL (4U)` tương ứng `1 tin gốc + 3 tin nhắc`; có thể đổi nhanh sang `(3U)` trong file header nếu muốn tổng 3 tin. Để trình diễn nhanh trên lớp, bật `#define DEMO_MODE` trong file header sẽ đổi `T_WAIT_MS = 10 000 ms` và `T_REMIND_MS = 30 000 ms`).*

### 6.3. Giao tiếp `USART1` Ring Buffer `256 B` & `AT_SMS_SubFSM` Không chặn

- **Cấu hình khởi tạo Module SIM 4G lúc bật nguồn:**
  1. `AT\r\n` $\rightarrow$ chờ `"OK"` (kiểm tra kết nối UART).
  2. `ATE0\r\n` $\rightarrow$ tắt nhại lệnh.
  3. `AT+CMGF=1\r\n` $\rightarrow$ chọn chế độ gửi/nhận SMS văn bản (`Text Mode`).
  4. `AT+CNMI=2,2,0,0,0\r\n` $\rightarrow$ đẩy thẳng nội dung tin nhắn đến (`+CMT:`) qua `USART1` để STM32 bắt lệnh `"ACK"`.
  5. `AT+CREG?\r\n` $\rightarrow$ xác nhận đăng ký mạng (`+CREG: 0,1` hoặc `0,5` $\rightarrow$ đặt `FLAGS.SIM_OK = 1`).
- **Máy trạng thái con gửi SMS không chặn (`AT_SMS_SubFSM` chạy mỗi tick `1 ms`):**

| Bước con | Lệnh phát qua `PA9 (TX)` | Phản hồi chờ trên Ring Buffer `RX` | Timeout | Xử lý khi lỗi / quá hạn |
| :---: | :--- | :--- | :---: | :--- |
| **`SMS_IDLE`** | Chờ yêu cầu từ `Alert_FSM` | Khi có yêu cầu gửi tin thứ `n` -> đặt `retry = 0`, sang `SMS_SET_TEXT` | - | - |
| **`SMS_SET_TEXT`** | `AT+CMGF=1\r\n` | Nhận `"OK"` -> sang `SMS_CMD_CMGS` | `1 000 ms` | Tăng `retry`; nếu `retry < 3` thử lại, đủ `3` lần thì báo lỗi (`SIM_OK = 0`) và về `SMS_IDLE`. |
| **`SMS_CMD_CMGS`** | `AT+CMGS="+84xxxxxxxxx"\r\n` | Nhận dấu nhắc `">"` (`0x3E`) -> sang `SMS_SEND_BODY` | `2 000 ms` | Gửi `0x1B (ESC)` hủy lệnh treo, tăng `retry` và quay lại `SMS_SET_TEXT`. |
| **`SMS_SEND_BODY`** | Nội dung tin nhắn + `0x1A (Ctrl+Z)` | Chuyển ngay sang `SMS_WAIT_OK` | `50 ms` | - |
| **`SMS_WAIT_OK`** | Chờ trạm BTS phản hồi *(vẫn nạp `IWDG` mỗi vòng lặp)* | Nhận `"+CMGS:"` kèm `"OK"` -> đặt `SMS_BUSY = 0`, về `SMS_IDLE` | `15 000 ms` | Nếu nhận `"ERROR"` hoặc quá `15 s`: tăng `retry` (tối đa `2` lần thử lại, tổng `3` lượt). Hết `3` lượt vẫn lỗi thì đặt `SIM_OK = 0` (nháy đèn `PC13`) và về `SMS_IDLE` để không treo hệ thống. |

- **Bắt tin nhắn `"ACK"` từ xa (`REMOTE_ACK`):** Bộ phân tích dòng nền đọc liên tục từ Ring Buffer `256 B`. Khi bắt được dòng `+CMT:` khớp số điện thoại người thân đã lưu, dòng nội dung kế tiếp được chuyển thành chữ in hoa; nếu chứa chuỗi `"ACK"`, cờ `REMOTE_ACK` được bật để `Alert_FSM` dừng báo động ngay lập tức.
- **Nội dung tin nhắn mẫu (`116 ký tự < 160 ký tự` GSM-7 không dấu):**
  ```text
  [CANH BAO NGA #1/4] Phat hien nguoi nha nga bat dong tai phong! Nhan tin "ACK" ve so nay hoac den kiem tra ngay.
  ```

### 6.4. 5 Quy tắc Viết Code C Nhúng An toàn trên `STM32CubeIDE HAL`

1. **Dùng kiểu nguyên cố định trong `<stdint.h>`:** Luôn dùng `uint8_t`, `uint16_t`, `uint32_t`, `bool` cho các biến giao thức, bộ đếm và cờ trạng thái.
2. **Chỉ dùng bộ nhớ tĩnh cố định:** Mọi bộ đệm `SPI` (`6 B`), `USART1 Ring Buffer` (`256 B`) và chuỗi AT khai báo mảng tĩnh (`static uint8_t`), không dùng `malloc` / `free` để tránh phân mảnh `20 KB SRAM`.
3. **Không chặn vòng lặp chính:** Không gọi `HAL_Delay()` bên trong `while(1)` khi đang chạy ứng dụng và tuyệt đối không gọi hàm trễ hay `printf` trong ngắt `ISR`.
4. **Khai báo `volatile` cho biến chia sẻ ngắt:** Các biến `g_tick_ms`, cờ nhận xong khung SPI và chỉ số Ring Buffer dùng chung giữa `ISR` và `main` đều khai báo `volatile`.
5. **Phép so sánh thời gian chống tràn `49,7 ngày`:** Mọi điều kiện hết hạn đều viết dạng hiệu không dấu `(uint32_t)(g_tick_ms - t_mark) >= duration_ms` và biên dịch sạch không cảnh báo với cờ `-Wall -Wextra`.

---

## 7. Đối sánh với `Milesight BX108-A` & Bảng Kiểm thử Nghiệm thu

### 7.1. Đối sánh khách quan với sản phẩm thương mại `Milesight AI Box BX108-A`

`Milesight BX108-A` vượt trội ở quy mô công nghiệp (`8 kênh 4K`, vỏ kim loại chịu nhiệt `-30°C ~ +70°C`, tích hợp phần mềm quản trị `VMS` bệnh viện). Trong khi đó, thiết kế của nhóm tối ưu đúng cho **1 phòng hộ gia đình Việt Nam** với chi phí mạch nhúng thấp (`< 1 triệu đồng` linh kiện mua mới khi tận dụng kit Lab), có sẵn còi/đèn, có cửa sổ chờ `30 s` tự hủy báo giả và nhắn tin SMS 4G độc lập Internet.

| Tiêu chí so sánh | Milesight AI Box `BX108-A` | Hệ thống của Nhóm (`Jetson Nano + STM32F103`) |
| :--- | :--- | :--- |
| **Quy mô & Đầu vào Camera** | `8 kênh` đồng thời (`1080p–4K`, `H.264/H.265`, `RTSP/ONVIF`) | `1 kênh` tối ưu cho 1 phòng (`EZVIZ C6N Pro 2K`, luồng phụ `16:9 @ 15 FPS`, `RTSP H.264/H.265`) |
| **Kiến trúc phần cứng** | 1 SoC Linux nhúng (đóng kín thông số chip và mô hình AI) | **Kiến trúc 2 tầng độc lập:** `Jetson Nano 4GB` (AI) + `STM32F103` (thời gian thực, còi/LED, SIM 4G) |
| **Thuật toán phát hiện ngã** | Luật *Fall Detection* đóng kín kèm vùng `ROI` và thời gian nằm | Công khai minh bạch: `YOLOv8n-Pose` 17 khớp + `ByteTrack` + pha rơi $v_y$ + góc cột sống + `1D-TCN` + `Bed ROI` |
| **Báo động tại chỗ (Bước 2)** | Chỉ có ngõ rơ-le `Alarm Out`, phải tự mua nguồn và đấu còi rời | Tích hợp sẵn trên bo: Còi `4 kHz` bíp kép + LED đỏ `2 Hz` kích hoạt `<= 5 ms` tại MCU |
| **Tự hủy trong `30 s` (Bước 3)** | Không công bố cơ chế đếm trễ `30 s` tự hủy báo giả | Tích hợp cửa sổ `30 s` tự hủy khi `PERSON_UP` hoặc nhấn nút `PB1` (`0` tốn SMS) |
| **Cứu hộ từ xa & Nhắc lại (Bước 4–5)** | Đẩy cảnh báo về phần mềm máy tính `VMS`; không có SIM gửi SMS | Gửi `SMS #1` trực tiếp qua sóng 4G không cần Internet, nhắc mỗi `300 s` (`× 3`), dừng ngay khi nhận `"ACK"` hoặc `PB1` |

### 7.2. Bảng 8 Bài Kiểm thử Nghiệm thu (`TC-01` .. `TC-08`)

| Mã TC | Liên kết chỉ tiêu | Cách thực hiện & Thiết bị đo | Tiêu chí đạt (Pass Criteria) |
| :---: | :---: | :--- | :--- |
| **`TC-01`** | `FR-01, NFR-01` | Chạy trực tuyến trên `Jetson Nano 4GB` với camera `EZVIZ` (`640×360`); diễn thử các động tác: đi lại, ngồi ghế sau bàn, cúi nhặt đồ, nằm lên vùng giường (`Bed ROI`) và ngã nằm yên ngoài vùng giường. | Tốc độ suy luận đạt **`>= 15 FPS`**; bắt đúng các tình huống ngã nằm yên đủ `T_LIE`; **0% báo giả** với động tác cúi nhặt đồ, ngồi ghế và nằm trong `Bed ROI`. |
| **`TC-02`** | `FR-02, NFR-02` | Kẹp Logic Analyzer vào `PA4 (NSS)`, `PB6 (Còi)`, `PB0 (LED)` khi gửi khung `FALL_CONFIRMED (0x10)`. | Độ trễ từ sườn lên `PA4` tới xung đầu tiên trên `PB6/PB0` **`<= 5 ms`** (toàn tuyến `< 100 ms`); còi `4,0 kHz ± 2%` bíp kép `1,1 s`; LED `2,0 Hz`. |
| **`TC-03`** | `FR-03, NFR-02` | Kích báo ngã vào `WAIT_30S`, đến giây thứ `10` thực hiện: (a) người ngã tự đứng dậy đi lại (`PERSON_UP`) và (b) nhấn nút `PB1` (`LOCAL_ACK`). | Còi và LED tắt ngay (`<= 30 ms` với `PB1`, `< 100 ms` sau khi đủ `T_UP = 1 s` với `PERSON_UP`); STM32 về `IDLE`; **`0` lệnh `AT+CMGS`** phát trên `PA9`. |
| **`TC-04`** | `FR-04, NFR-02` | Để người nằm bất động vượt quá mốc chờ (`30 s` bản chuẩn, hoặc `10 s` ở `DEMO_MODE`), đo mốc phát lệnh gửi tin trên `USART1 (PA9)` và kiểm tra điện thoại người thân. | STM32 chuyển sang `ALARM_SMS` và bắt đầu gửi chuỗi AT tại **`t0 + 30,0 s ± 1,0 s`** (`10,0 s ± 1,0 s` ở `DEMO_MODE`); điện thoại người thân nhận đủ nội dung `SMS #1`. |
| **`TC-05`** | `FR-05, NFR-02` | Để trôi qua mốc nhắc lần 1 (`t0 + 330 s`, hoặc `t0 + 40 s` ở `DEMO_MODE`) để nhận `SMS #2`; sau đó từ điện thoại người thân nhắn trả lời `"ACK"` (hoặc nhấn `PB1`). | `SMS #2` phát đúng **`t0 + 330 s ± 2,0 s`** (`40 s ± 1,0 s` ở `DEMO_MODE`); ngay khi nhận `"ACK"`, còi/LED tắt, cờ `MISO` bật `0x04` (Jetson không kích lặp lại còi) và **không gửi `SMS #3, #4`**. |
| **`TC-06`** | `NFR-03` | Chèn lỗi đảo `1–3 bit` vào khung `SPI1 MOSI` hoặc tạo nhiễu xung trên dây `SCK`, theo dõi khung phản hồi `MISO` và trạng thái `STM32`. | STM32 loại bỏ 100% khung sai `CRC-8`; nhờ ngắt `EXTI4 (PA4)` và cơ chế đồng bộ vòng kín, khung hợp lệ tiếp theo được nhận đúng và giữ đồng bộ trạng thái. |
| **`TC-07`** | `NFR-04, NFR-05` | (a) Rút dây cáp `SPI1` ở giây thứ `10` của `WAIT_30S`; (b) Tháo anten SIM 4G ép lệnh `AT+CMGS` quá hạn `15 s` nhiều lần. | (a) Đèn `PC13` bật báo lỗi sau `~1,0 s`, nhưng STM32 vẫn tự đếm đủ `30 s` và gửi `SMS #1`; (b) Trong suốt quá trình chờ mạng và thử lại, **`IWDG` không reset MCU**. |
| **`TC-08`** | `NFR-05` | Đo đồng thời áp nguồn đầu vào Module SIM (`LM2596S`) và áp `3,3 V` của `STM32F103` bằng Oscilloscope / đồng hồ số lúc SIM đang phát sóng gửi `SMS #1`. | Nhánh nguồn SIM không sụt xuống dưới ngưỡng cắt của module (`>= 3,4 V` với `VBAT` / `>= 4,5 V` với `VIN 5 V`); đường `3,3 V` của STM32 ổn định, không reset chip. |

### 7.3. Tài liệu tham chiếu kỹ thuật

1. **STMicroelectronics – `STM32F103x8 / STM32F103xB Datasheet (DS5319)` & `Reference Manual (RM0008)`:** Xác minh cây xung nhịp `72 MHz` (`APB2 = 72 MHz`, `APB1 = 36 MHz`), thanh ghi `BRR` của `USART1`, `SPI1`, `TIM2/TIM4` và dải xung `LSI 30–60 kHz` của `IWDG`.
2. **Milesight – `8-CH AI Box BX108-A Official Datasheet`:** [Milesight BX108-A](https://www.milesight.com/security/product/ai-box/bx108-a) và hồ sơ đối chiếu [01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx](./01_KHAO_SAT_SAN_PHAM_PHAT_HIEN_NGA_AI.xlsx).
3. **AltumView – `Sentinare Use-Case & Configuration Guide`:** [AltumView Sentinare](https://www.altumview.com/) *(cơ chế cửa sổ trễ 30 giây tự hủy báo giả)*.
4. **SIMCom & Quectel – `A7670C / A7680C / EC200U-CN Hardware Design & 3GPP AT Command Manual`:** Xác minh nguồn dòng đỉnh `2,0 A` và tập lệnh chuẩn `AT+CMGF=1`, `AT+CMGS`, `AT+CNMI=2,2,0,0,0`.
5. **NVIDIA / Texas Instruments – `Jetson Nano 40-Pin Expansion Header Application Note` & `TI TXB0108 Datasheet`:** Xác minh yêu cầu trở tải `> 50 kΩ` (`Input Floating`) trên các chân `SPI1` kết nối giữa Jetson Nano và STM32.
