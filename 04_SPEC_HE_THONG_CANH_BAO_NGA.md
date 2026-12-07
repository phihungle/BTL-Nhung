# Đặc tả Kỹ thuật Hệ thống Cảnh báo Té ngã 1 Camera (`Jetson Nano + STM32F103`)

> **Tóm tắt:** Thiết bị cảnh báo té ngã lắp trong phòng người cao tuổi hoặc người bệnh, tận dụng 1 camera IP sẵn có truyền qua mạng LAN nội bộ. **NVIDIA Jetson Nano 4GB** xử lý hình ảnh để xác nhận ca ngã nằm bất động; **STM32F103C8T6 Bluepill** đảm nhiệm toàn bộ đồng hồ thời gian thực, kích còi/đèn tại chỗ, nhận nút bấm hủy và điều khiển **Module SIM 4G LTE Cat.1** gửi tin nhắn SMS cứu hộ trực tiếp cho người thân không cần Internet.

## 1. Chỉ tiêu Kỹ thuật Hệ thống

### 1.1. Chỉ tiêu Chức năng (`FR-01` .. `FR-05`)

5 yêu cầu chức năng ánh xạ 1–1 với 5 bước của đề bài:

| Mã | Bước trong luồng | Mô tả yêu cầu chức năng | Điều kiện nghiệm thu |
| :---: | :--- | :--- | :--- |
| **`FR-01`** | **1. Camera phát hiện ngã & nằm bất động** | Jetson phân tích luồng `RTSP` từ camera IP, phát lệnh `FALL_CONFIRMED (0x10)` khi có người chuyển qua pha sập rơi sang nằm bất động liên tục đủ `T_LIE` ngoài vùng giường ngủ (`Bed ROI`). | `T_LIE` cấu hình được trong `2,0 – 5,0 s` (mặc định `2,1 s`); không báo giả khi đi lại, cúi nhặt đồ hoặc nằm trên vùng giường đã khoanh. |
| **`FR-02`** | **2. Bật còi bíp kép & LED đỏ tại chỗ** | Khi đang ở `IDLE` và nhận lệnh `FALL_CONFIRMED` hợp lệ qua `SPI1`, STM32 chuyển sang `WAIT_30S`, lập tức bật còi piezo `4 kHz` và đèn LED đỏ `2 Hz`. | Còi phát nhịp bíp kép (`150 ms` kêu – `100 ms` nghỉ – `150 ms` kêu – `700 ms` nghỉ, chu kỳ `1,1 s`); LED đỏ nháy đều `2 Hz` (`250 ms` sáng / `250 ms` tắt). |
| **`FR-03`** | **3. Cửa sổ chờ `30 giây` tự hủy báo giả** | Trong `30 s` đầu kể từ mốc xác nhận `t0`, nếu không còn người nào nằm ngã (`PERSON_UP`) hoặc có người nhấn nút cứng `PB1` (`LOCAL_ACK`), STM32 lập tức tắt còi, tắt LED đỏ và quay về `IDLE`. | Tắt báo động ngay trong cửa sổ `30 s` và **`0` tin nhắn SMS** được gửi ra ngoài. Để tính `PERSON_UP`, người ngã phải đứng/đi lại liên tục đủ `T_UP = 1,0 s`. |
| **`FR-04`** | **4. Hết `30 giây` tự động gửi `SMS #1`** | Khi đủ `30 s` từ mốc `t0` mà chưa có `PERSON_UP` hoặc `PB1`, STM32 chuyển sang `ALARM_SMS`, giữ nguyên còi/LED và điều khiển Module SIM 4G gửi `SMS #1` tới số điện thoại người thân. | Nội dung tin nhắn `<= 160` ký tự không dấu (`1 SMS` chuẩn GSM-7). Nếu mạng lỗi hoặc quá hạn `15 s`, tự thử lại tối đa `2 lần` (tổng tối đa `3 lần phát/tin`). |
| **`FR-05`** | **5. Nhắc lại mỗi `300 giây` & Dừng khi có `ACK`** | Trong trạng thái `ALARM_SMS`, nếu chưa được xác nhận, STM32 tiếp tục gửi nhắc tại `t0 + 330 s` (`SMS #2`), `t0 + 630 s` (`SMS #3`) và `t0 + 930 s` (`SMS #4`). Sau tin thứ 4 dừng gửi thêm SMS nhưng vẫn giữ còi + LED tại phòng. | Dừng toàn bộ còi, LED và hủy mọi tin nhắn còn lại, quay về `IDLE` ngay khi xảy ra 1 trong 3 sự kiện: nhấn nút `PB1`, điện thoại người thân nhắn trả lời `"ACK"`, hoặc Jetson báo `PERSON_UP`. |

### 1.2. Chỉ tiêu Phi chức năng (`NFR-01` .. `NFR-06`)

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
