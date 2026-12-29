# SỔ TAY DỰ ÁN HỆ THỐNG PHÁT HIỆN & CẢNH BÁO TÉ NGÃ (`Embedded/`)

> **Kiến trúc tổng thể:** Camera IP `EZVIZ C6N Pro 2K` (RTSP `15 FPS`) → **NVIDIA Jetson Nano 4GB** (`YOLOv8n-Pose` TensorRT FP16 + ByteTrack + 1D-TCN, `SPI1 Master`) → **STM32F103C8T6 Bluepill** (`C99 MISRA-C:2012`, `SPI1 Slave` + `Alert_FSM` + `IWDG ~1s`) → **SIMCom A7670C-LANS** (4G LTE SMS + VoLTE `REMOTE_ACK`) + Còi Active + LED Đỏ + Nút `LOCAL_ACK`.

---

## 1. Cấu trúc thư mục `Embedded/` (đánh số trực quan `01 → 04`)

Thư mục `/home/manhduy/Documents/Embedded/` được sắp xếp thành **1 sổ tay gốc** và **4 thư mục đánh số theo luồng hệ thống** để giảng viên hoặc sinh viên mới nhìn vào là hiểu ngay cấu trúc toàn dự án:

```text
Embedded/
├── GUIDE.md                             # Sổ tay tổng hợp: cấu trúc, 16 test cases, lệnh chạy & demo
├── 01_firmware_stm32/                   # [1] Firmware STM32F103C8T6 (SPI1 Slave, Alert_FSM, SIM 4G, MISRA-C)
│   ├── App/
│   │   ├── Inc/                         # Header ứng dụng (app_config, alert_fsm, drv_spi_proto, drv_sim_at...)
│   │   └── Src/                         # Source C99 100% non-blocking, đạt chuẩn MISRA-C:2012 (0 lỗi)
│   ├── Core/                            # Khởi tạo ngoại vi STM32CubeMX (SPI1 PA6=LOW, USART1, TIM2, IWDG)
│   ├── Drivers/                         # Thư viện CMSIS & STM32F1xx HAL (bắt buộc để biên dịch)
│   ├── build/Debug/FallAlert_STM32.elf  # File firmware đã biên dịch sẵn sàng nạp
│   ├── FallAlert_STM32.ioc              # File cấu hình chân STM32CubeMX
│   ├── flash.sh                         # 1 lệnh: build + nạp OpenOCD qua ST-Link V2
│   └── check_misra.sh                   # 1 lệnh: kiểm tra chuẩn MISRA-C:2012 bằng Cppcheck
├── 02_team_repo/                        # [2] Repo Git chung của nhóm (github.com/phihungle/BTL-Nhung)
│   ├── ai_model_workspace/              # Mã nguồn AI Jetson Nano (TensorRT FP16, ByteTrack, 1D-TCN, SPI1)
│   ├── sim_a7670c/                      # Gói driver SIM A7670C độc lập (nhánh SIM_A7670C, có chú thích TV)
│   ├── STM32_Firmware/                  # Thư mục firmware tổng hợp của nhóm
│   └── 04_Full_SPEC_HE_THONG_CANH_BAO_NGA.md # Đặc tả kỹ thuật đầy đủ của đồ án
├── 03_docs/                             # [3] Toàn bộ tài liệu kỹ thuật, sơ đồ mạch & slide thuyết trình
│   ├── datasheet_a7670x.pdf             # Datasheet phần cứng chính hãng SIMCom A7670x
│   ├── circuit_full.png                 # Sơ đồ kết nối mạch hoàn chỉnh (3120×1900, có Jetson J41)
│   ├── circuit_full.svg                 # File vector gốc của sơ đồ mạch hoàn chỉnh
│   ├── circuit_interactive.html         # Sơ đồ lắp mạch tương tác mở trên trình duyệt
│   └── slides/                          # Bộ slide thuyết trình phần Module SIM 4G & VoLTE
│       ├── sim_volte_deck.html          # 6 slide demo thuyết trình (chỉnh sửa trực tiếp được chữ)
│       ├── fig1_sim_wiring.{png,svg}    # Hình 1: Đấu nối phần cứng SIM A7670C
│       ├── fig2_sms_fsm.{png,svg}       # Hình 2: Lưu đồ Sub-FSM gửi SMS bất đồng bộ
│       └── fig3_ack_timeline.{png,svg}  # Hình 3: Dòng thời gian 30s / 300s×3 & ACK
└── 04_demos/                            # [4] Kho video demo (.mp4) & log sự kiện (.json) chạy thật trên Jetson
    ├── README.md                        # Danh mục mô tả chi tiết từng bản ghi 01..07
    ├── pull_from_jetson.sh              # Script tự động kéo video/JSON mới từ Jetson & đánh số thứ tự
    ├── 01_initial_test.mp4              # Video thử nghiệm đầu tiên
    ├── 02_spi_demo_v1.mp4               # Demo ghép SPI1 lần 1
    ├── 03_spi_no_event.{mp4,json}       # Test sinh hoạt bình thường (0 báo giả)
    ├── 04_spi_multi_person.{mp4,json}   # Test đa đối tượng (2 người, 6 sự kiện)
    ├── 05_fall_recovery_1.{mp4,json}    # Test ngã → tự đứng dậy (lần 1)
    ├── 06_fall_recovery_2.{mp4,json}    # Test ngã → tự đứng dậy (lần 2)
    └── 07_fall_spi_sim_ok.{mp4,json}    # Test ngã + SPI1 + SIM_OK=1 (3 sự kiện)
```

### Quy ước đặt tên & các mục thừa đã dọn bỏ
- **Đánh số `01 → 04` theo vai trò:** `01_firmware_stm32` (phần nhúng lõi) → `02_team_repo` (AI Jetson & SPEC chung) → `03_docs` (sơ đồ, datasheet, slide) → `04_demos` (minh chứng chạy thật).
- **Đã kiểm tra và xóa an toàn các mục cũ/trùng lặp:** `STM32CubeMX File/` (bản test cũ 06/12), bản sao lẻ `sim_a7670c/` ở gốc (đã có bản mới hơn trong `02_team_repo/sim_a7670c/`), `08_test_ai_only.mp4` (trùng MD5 với bản `07`), và sơ đồ cũ trước khi ghép Jetson (`so_do_ket_noi_chan_toan_bo`).

> **Lưu ý bảo mật:** Khi đẩy code, báo cáo hoặc slide ra bên ngoài / GitHub, luôn che 6 số cuối của số điện thoại người thân thành `0968xxxxxx` / `+84968xxxxxx`.

---

## 2. Bộ kịch bản kiểm thử toàn diện (Test Matrix — 16 Test Cases)

Trước ngày bảo vệ, chạy kiểm tra đủ **5 nhóm test** dưới đây để chắc chắn hệ thống không lỗi vặt trong mọi tình huống thực tế.

### Nhóm A — Nguồn điện & Khởi động nguội (Hardware Power-On)
| Mã TC | Tình huống kiểm tra | Cách thực hiện | Dấu hiệu ĐẠT |
| :---: | :--- | :--- | :--- |
| **TC-A1** | Tự kiểm tra lúc bật nguồn (`Startup Self-Test`) | Cấp nguồn cho Jetson (`5V/4A`) + STM32 (từ Pin 2/4 Jetson, đã rút ST-Link V2) | Ngay khi lên điện, còi kêu **1 bíp `0.5s`** + LED đỏ (`PB0`) sáng `0.5s` rồi tắt; đèn `PWR` Bluepill sáng; không linh kiện nào nóng. |
| **TC-A2** | Nguồn & Sóng 4G của SIM A7670C | Cấp nguồn cho A7670C bằng **củ sạc Honor `5V/2A` + cáp USB-C dữ liệu tốt** (chân `7: 5V` để trống, nối `6: GND` chung mass) | Đèn `PWR` sáng đứng yên (không nhấp nháy); sau `10–15s` đèn `SYS` chuyển sang **nháy chậm (~1 lần / 2 giây)**. |
| **TC-A3** | An toàn nạp lại code (chống chập 2 nguồn) | Rút dây `5V` nối vào Bluepill trước khi cắm ST-Link V2 (`3.3V`) | `lsusb` hiện `0483:3748 ST-LINK/V2`, `./flash.sh` báo `Verified OK`, không sụt cổng USB laptop. |

### Nhóm B — Giao tiếp SPI1 Jetson Nano ↔ STM32
| Mã TC | Tình huống kiểm tra | Cách thực hiện | Dấu hiệu ĐẠT |
| :---: | :--- | :--- | :--- |
| **TC-B1** | Handshake SPI1 `500 kHz`, Mode 0, CRC-8 | Chạy `python3 ~/test_spi.py` trên Jetson (20 Heartbeat `15 Hz` + 1 `SELFTEST`) | **21/21 gói `CRC_OK=True` (100%)**, `ACK_SEQ` tăng đều `1..20`, `FAULT_HB=0`, **`SIM_OK=1`**, đèn **`PC13` trên Bluepill TẮT HẲN**, cuối lệnh còi bíp `0.5s`. |
| **TC-B2** | Chống lặp lệnh (`SEQ` Deduplication) & Bit-Slip | Gửi lặp cùng `SEQ` cho `FALL_CONFIRMED` hoặc rút/cắm lại nhẹ khi đang chạy | Cùng `SEQ` chỉ kích hoạt 1 lần; khung lỗi CRC hoặc thiếu byte bị `EXTI4` resync tự phục hồi ở khung kế tiếp. |
| **TC-B3** | Độ ổn định đường truyền lâu dài (Stress Test) | Chạy Heartbeat `15 Hz` liên tục `5–10 phút` (~5.000–9.000 khung) | Tỉ lệ lỗi CRC `< 0.1%` (thực tế dây `< 15 cm` chung Star-GND là `0` lỗi), `STATE` ổn định `IDLE`. |

### Nhóm C — Luồng cảnh báo ngã & Xác nhận ACK (Core FSM — `FR-01` → `FR-05`)
| Mã TC | Tình huống kiểm tra | Cách thực hiện | Dấu hiệu ĐẠT |
| :---: | :--- | :--- | :--- |
| **TC-C1** | **Ngã → Tự đứng dậy trong `< 30 giây`** (`FR-03`) | Chạy `TEST A` (`test_fall_e2e.py`) hoặc diễn ngã rồi đứng dậy sau `5–10s` | Còi kêu **bíp kép (`150-100-150-700 ms`)** + LED đỏ nháy **`2 Hz`** (`STATE=ALERT`); ngay khi đứng dậy (`PERSON_UP`) còi & LED tắt lập tức, về `IDLE`, **0 SMS gửi đi**. |
| **TC-C2** | **Ngã nằm yên `> 30 giây` → Gửi SMS #1** (`FR-04`) | Chạy `TEST B` hoặc nằm yên trước camera quá `30s` | Đúng mốc `t0 + 30s`, STM32 nhảy `ALERT → SENDING → WAIT_ACK`, `SMS_SENT` tăng lên `1`, điện thoại người thân nhận được **SMS cảnh báo #1**. |
| **TC-C3** | **Nhắc lại mỗi `300s` (tối đa 3 lần) & `EXHAUSTED`** (`FR-05`) | Để yên không bấm ACK và không đứng dậy đủ `15,5 phút` (chạy test trước 1 lần ở nhà) | Gửi thêm SMS nhắc ở `t0 + 330s`, `t0 + 630s`, `t0 + 930s` (tổng 4 SMS); sau SMS #4 chuyển `EXHAUSTED` — còi đổi sang **bíp thưa 5 giây/lần**, LED đỏ vẫn nháy `2 Hz`. |
| **TC-C4** | **Tắt còi tại chỗ (`LOCAL_ACK`)** | Khi còi đang kêu (`ALERT` / `WAIT_ACK` / `EXHAUSTED`), bấm nút `PB1` (kéo `PB1 → GND` `≥ 20 ms`) | Còi & LED tắt ngay lập tức, `STATE` về `IDLE`, dừng mọi lịch nhắc SMS. |
| **TC-C5** | **Tắt còi từ xa bằng Gọi nhỡ VoLTE (`REMOTE_ACK`)** | Khi ở `WAIT_ACK` (hoặc `ALERT`), dùng **đúng số điện thoại người thân** gọi vào số SIM trên mạch | Sau 1–2 hồi chuông, A7670C nhận `+CLIP:` khớp 9 số cuối, **tự gửi `AT+CHUP` cúp máy**, còi & LED tắt ngay, về `IDLE`. |
| **TC-C6** | **Tắt còi từ xa bằng SMS `"ACK"` (`REMOTE_ACK`)** | Dùng **đúng số người thân** nhắn tin `ACK` (hoặc `ack`) tới số SIM trên mạch | A7670C nhận `+CMT:`, khớp 9 số cuối & chữ `ACK` → còi & LED tắt ngay, về `IDLE`. |
| **TC-C7** | **Chống số lạ hủy nhầm (Security Check)** | Dùng **một số điện thoại khác** (không phải số người thân) gọi vào SIM hoặc nhắn `ACK` lúc đang báo động | Hệ thống **PHẢI bỏ qua** — còi & LED tiếp tục kêu bình thường, không về `IDLE`. |
| **TC-C8** | **Tự đứng dậy sau khi đã gửi SMS #1 (`SEND_RECOVERY`)** | Chờ qua `30s` cho gửi xong SMS #1 (`WAIT_ACK`), sau đó đứng dậy (`PERSON_UP`) | Còi & LED tắt ngay, STM32 chuyển `SEND_RECOVERY → IDLE` và gửi thêm **1 SMS báo đã tự đứng dậy an toàn**. |

### Nhóm D — AI Camera EZVIZ C6N thực tế (Real-world Scenarios)
| Mã TC | Tình huống kiểm tra | Cách thực hiện | Dấu hiệu ĐẠT |
| :---: | :--- | :--- | :--- |
| **TC-D1** | **Chống báo giả sinh hoạt thường ngày** | Trước camera: đi lại nhanh, ngồi xuống ghế, cúi nhặt đồ, nằm lên giường (đã khoanh `Bed ROI` bằng phím `b`) | AI giữ trạng thái an toàn, **không phát `FALL_CONFIRMED`**, còi không kêu. |
| **TC-D2** | **Ánh sáng yếu / Nhiều người trong phòng** | Tắt đèn bật hồng ngoại IR ban đêm; hoặc có 2 người (1 người đi lại, 1 người ngã nằm yên `≥ 2.1s`) | Bộ tăng cường IR đêm & ByteTrack đa đối tượng vẫn nhận đúng người ngã và gửi `FALL_CONFIRMED` mà không mất track. |

### Nhóm E — Độ tin cậy & An toàn sự cố (Fault Tolerance — `NFR-01`)
| Mã TC | Tình huống kiểm tra | Cách thực hiện | Dấu hiệu ĐẠT |
| :---: | :--- | :--- | :--- |
| **TC-E1** | **Độc lập khi Jetson treo / mất điện (`NFR-01`)** | Kích hoạt ngã (`STATE=ALERT`), rồi nhấn `Ctrl+C` tắt hẳn chương trình trên Jetson | Sau `1s` đèn `PC13` sáng báo mất Heartbeat, **nhưng còi + LED + bộ đếm `30s` và gửi SMS của STM32 vẫn tiếp tục hoàn toàn độc lập**. |
| **TC-E2** | **Tự phục hồi lỗi mạng SIM & Watchdog `IWDG`** | Mô phỏng lỗi gửi SMS (tháo tạm anten hoặc SIM 0đ lúc tới giây `30s`) | STM32 thử lại tối đa 3 lần (không chặn còi/LED), tự kéo Hard Reset SIM qua `PB5 → 2N3904`, SIM tự lên lại `SIM_OK=1` sau ~6s, **STM32 không bị reset Watchdog**. |
| **TC-E3** | **Chịu xung dòng đồng thời (Power Stress)** | Cho còi kêu + LED nháy + gửi SMS cùng lúc ở giây `30s` | Đèn `PWR` A7670C không chớp tắt, STM32 không reboot (không bíp Self-Test lại), Jetson không sập nguồn. |

---

## 3. Quy trình Set-up, Vận hành & Báo cáo trên lớp

### 3.1. Checklist chuẩn bị trước khi mang lên lớp
- [ ] **Phần cứng:** Jetson Nano 4GB + nguồn giắc tròn **`5V / 4A`** (đã cắm **jumper `J48`**), STM32 Bluepill (đã rút ST-Link V2), Module SIM A7670C + anten IPEX bấm chặt + **củ sạc Honor `5V / 2A` kèm đúng sợi cáp USB-C dữ liệu tốt**, Camera EZVIZ C6N Pro 2K + nguồn + dây mạng LAN (nối trực tiếp vào cổng `eth0` Jetson), dây Micro-USB (nối Jetson ↔ Laptop Ubuntu).
- [ ] **Thẻ SIM:** Đã nạp tiền (**≥ 10.000đ** để gửi đủ tin nhắn demo), chưa bị khóa chiều gọi/nhắn tin, điện thoại người thân đã bật chuông.
- [ ] **Camera EZVIZ (cài đặt sẵn 1 lần trên App EZVIZ):**
  - **Bật `RTSP` (cổng `554`)** trong *Xem trực tiếp qua mạng LAN (LAN Live View)*.
  - **Tắt `Theo dõi chuyển động (Auto-Tracking)`** để cố định góc quay.
  - **Tắt `Mã hóa hình ảnh (Image Encryption)`** nếu đang bật.
  - Ghi nhớ mã **Verification Code 6 chữ in hoa** dưới đáy camera (hiện tại: `BWKUYM`).
- [ ] **Kiểm tra dây nối (xem ảnh `03_docs/circuit_full.png`):**
  - **5 dây SPI1 ngắn `< 15 cm`:** `Pin 24 → PA4`, `Pin 23 → PA5`, `Pin 21 ← PA6`, `Pin 19 → PA7`, `Pin 25 ↔ Star-GND` *(tách dây `PA5 SCK` không dính sát `PA6 MISO`)*.
  - **Nguồn STM32 chạy độc lập:** `Pin 2` (hoặc `Pin 4`, `5V`) trên Jetson → chân `5V` trên Bluepill *(tuyệt đối không cắm đồng thời ST-Link V2)*.
  - **4 dây SIM A7670C ↔ STM32:** `3:TXD → PA10`, `4:RXD → PA9`, `5:RST ← chân C 2N3904` (`PB5 → 1.181kΩ → B`, `E → GND`), `6:GND ↔ Star-GND`; chân `7:5V` **để trống**.
  - **Cảnh báo tại chỗ:** Còi Active (`VCC → 3.3V`, `I/O → PB6`, `GND`), LED đỏ (`PB0 → 216Ω → chân dài → chân ngắn → GND`), Nút `LOCAL_ACK` (`PB1` & `GND` nối vào **2 chân chéo góc** của nút 4 chân).
- [ ] **Dự phòng:** Mang theo video demo quay sẵn trong `04_demos/` phòng khi phòng bảo vệ mất sóng 4G.

---

### 3.2. Trình tự bật nguồn & Đọc đèn trạng thái (Power-On Sequence)
1. Cắm dây LAN giữa Camera EZVIZ và cổng `eth0` của Jetson Nano; cắm nguồn Camera.
2. Cắm củ sạc **Honor `5V / 2A` + cáp USB-C dữ liệu** vào cổng USB-C của SIM A7670C.
3. Cắm nguồn **`5V / 4A`** vào Jetson Nano (Bluepill tự lên nguồn từ Pin 2/4 Jetson và kêu **1 tiếng bíp `0.5s`**).
4. Cắm dây Micro-USB từ Jetson vào Laptop Ubuntu (để SSH điều khiển tại `192.168.55.1`).
5. Đợi **15–20 giây** rồi đối chiếu nhanh bảng đèn:

| Đèn báo | Trạng thái ĐẠT | Trạng thái LỖI & Cách xử lý nhanh |
| :--- | :--- | :--- |
| **`PWR` (A7670C)** | Sáng đứng yên | Nhấp nháy / tắt → kiểm tra lại củ sạc `5V/2A` & cáp USB-C dữ liệu. |
| **`SYS` (A7670C)** | **Nháy chậm (~1 lần / 2s)** | Nháy nhanh mãi → ấn chặt anten IPEX, kiểm tra thẻ SIM, đưa gần cửa sổ. |
| **`PWR` (Bluepill)** | Sáng đỏ đứng yên | Tắt → kiểm tra dây `5V` từ Pin 2/4 Jetson vào Bluepill. |
| **`PC13` (Bluepill)** | **TẮT HẲN** khi Jetson đang chạy AI | **Sáng đứng yên:** chưa chạy code Jetson hoặc lỏng 5 dây SPI.<br>**Nháy nhanh 5 Hz:** SPI OK nhưng `SIM_OK=0` → bấm nút Reset trên Bluepill 1 cái đợi 10s, kiểm tra 3 dây UART SIM. |

---

### 3.3. Tổng hợp toàn bộ các lệnh vận hành thực tế

#### A. Kết nối vào Jetson Nano từ Laptop Ubuntu
- **Chế độ có cửa sổ video `--show` hiển thị trên màn hình Laptop** *(khuyên dùng khi demo)*:
  ```bash
  ssh -Y Duy@192.168.55.1
  ```
- **Chế độ chỉ chạy terminal (không cửa sổ đồ họa):**
  ```bash
  ssh Duy@192.168.55.1
  ```

#### B. Kiểm tra IP Camera EZVIZ (qua dây LAN `eth0`) & cổng RTSP `554` (chạy trên Jetson)
```bash
ip neigh show dev eth0; cat /var/lib/misc/dnsmasq.leases 2>/dev/null
```
Kiểm tra cổng RTSP `554` đã mở chưa *(thay `10.42.0.51` bằng IP vừa hiện ở trên nếu khác)*:
```bash
nc -zv 10.42.0.51 554
```
*(Thấy `succeeded!` là Camera sẵn sàng).*

#### C. Kiểm tra nhanh lớp nhúng trước khi chạy Camera (tùy chọn, chạy trên Jetson)
1. **Test đường truyền SPI1 + `SIM_OK` + `SELFTEST` (3 giây):**
   ```bash
   python3 ~/test_spi.py
   ```
   → Đạt khi **21/21 `CRC_OK=True`**, `SIM_OK=1`, `FAULT_HB=0`, còi bíp `0.5s`.
2. **Test giả lập trọn bộ Ngã → Đứng dậy → 30s SMS → Gọi nhỡ tắt còi (không cần Camera):**
   ```bash
   python3 ~/test_fall_e2e.py
   ```

#### D. Chạy TOÀN BỘ HỆ THỐNG THẬT (Camera EZVIZ + AI TensorRT + SPI1 + STM32 + SIM 4G)
*(Đảm bảo đã đồng bộ tốc độ SPI về `500 kHz` một lần duy nhất: `sed -i 's/1000000/500000/g' ~/fall_ai_edge/src/spi_master_driver.py`)*

- **1. Chạy Demo chuẩn CÓ cửa sổ video khung xương & trạng thái STM32:**
  ```bash
  cd ~/fall_ai_edge && bash scripts/jetson_setup_and_run.sh 10.42.0.51 BWKUYM --show
  ```
  *(Đợi `5–10 giây` sau dòng `[hevc]` để TensorRT nạp xong lên GPU, cửa sổ video sẽ tự bật lên. Nếu Jetson cắm màn hình HDMI riêng, thêm `DISPLAY=:0` ở đầu lệnh).*

- **2. Chạy Demo KHÔNG mở cửa sổ (nhẹ nhất, không tốn băng thông SSH):**
  ```bash
  cd ~/fall_ai_edge && bash scripts/jetson_setup_and_run.sh 10.42.0.51 BWKUYM
  ```

- **3. Chạy Demo KÈM QUAY LƯU VIDEO & LOG JSON (để nộp báo cáo / lưu minh chứng):**
  ```bash
  cd ~/fall_ai_edge && bash scripts/jetson_setup_and_run.sh 10.42.0.51 BWKUYM --show --out-video ~/demo_bao_ve.mp4 --out-json ~/demo_bao_ve.json
  ```

- **4. Khoanh nhanh vùng giường ngủ (`Bed ROI`) chống báo giả:**
  - Nhấn phím **`b`** ngay lúc cửa sổ `--show` đang mở → click 4 góc giường → bấm **`s`** để lưu.
- **5. Dừng chương trình:** Nhấn phím **`q`** trên cửa sổ video hoặc **`Ctrl + C`** trong terminal.

#### E. Kéo video & log từ Jetson về Laptop Ubuntu (chạy trên Laptop `manhduy@...`)
- **Dùng script tự đánh số trong `04_demos/`:**
  ```bash
  bash /home/manhduy/Documents/Embedded/04_demos/pull_from_jetson.sh demo_bao_ve
  ```
- **Hoặc mở trực tiếp thư mục `/home/Duy/` trên giao diện Files của Ubuntu:**
  Mở ứng dụng **Files** → nhấn `Ctrl + L` → gõ `sftp://Duy@192.168.55.1/home/Duy` → Enter.

#### F. Lệnh bảo trì Firmware STM32 & Kiểm tra SIM khi cần (chạy trên Laptop Ubuntu)
- **Kiểm tra MISRA-C:2012 (`0 lỗi, 0 cảnh báo`):**
  ```bash
  cd /home/manhduy/Documents/Embedded/01_firmware_stm32 && ./check_misra.sh
  ```
- **Biên dịch & nạp lại STM32** *(nhớ tạm rút dây `5V` vào Bluepill trước khi cắm ST-Link V2)*:
  ```bash
  cd /home/manhduy/Documents/Embedded/01_firmware_stm32 && ./flash.sh
  ```
- **Kiểm tra AT trực tiếp SIM A7670C trên Ubuntu** *(cắm cáp USB-C dữ liệu vào laptop, tạm rút dây `RST` SIM)*:
  ```bash
  ls /dev/ttyUSB* && sudo picocom -b 115200 /dev/ttyUSB2
  ```
  Gõ kiểm tra: `AT`, `AT+CPIN?` (`READY`), `AT+CSQ` (`>10`), `AT+CEREG?` (`x,1`), `AT+COPS?` (`Viettel,7`), `AT+IPR?` (`115200`). Thoát `picocom`: `Ctrl+A` rồi `Ctrl+X`.

---

### 3.4. Kịch bản Demo 4 phút trước Giảng viên
1. **Phút 1 — Khởi động & chứng minh sẵn sàng:**
   - Chạy `jetson_setup_and_run.sh 10.42.0.51 BWKUYM --show`.
   - Chỉ cho giảng viên: đèn **`PC13` tắt hẳn** (SPI1 `500 kHz` CRC-8 OK + SIM 4G `SIM_OK=1`), màn hình hiển thị khung xương 17 khớp và góc trên ghi **`STM32: IDLE`**.
2. **Phút 2 — Kịch bản chống báo động giả (`< 30s`):**
   - Diễn ngã trước camera (nằm bất động ~2.1s) → màn hình nhảy `STM32: WAIT_30S`, **còi kêu bíp kép + LED đỏ nháy `2 Hz`**.
   - Đứng dậy sau ~5–8 giây → AI phát `PERSON_UP` → **còi & LED tắt ngay**, về `IDLE`, **không gửi SMS**.
3. **Phút 3 — Kịch bản ngã thật (`> 30s`) → SMS 4G + Tắt còi từ xa bằng VoLTE (`REMOTE_ACK`):**
   - Diễn ngã và nằm yên **quá 30 giây** → đúng mốc `30s`, STM32 chuyển `ALARM_SMS → WAIT_ACK`, điện thoại người thân nhận **SMS cảnh báo #1** (đưa điện thoại cho giảng viên xem).
   - Dùng điện thoại người thân **gọi nhỡ vào số SIM trên mạch** → sau 1–2 hồi chuông, A7670C tự cúp máy (`AT+CHUP`) và **còi + LED tắt ngay lập tức**.
4. **Phút 4 — Kịch bản an toàn nhúng (`LOCAL_ACK` & độc lập sự cố `NFR-01`):**
   - Kích hoạt báo động rồi nhấn nút **`PB1` (`LOCAL_ACK`)** → tắt còi tức thì.
   - Kích hoạt báo động rồi bấm **`Ctrl+C` dừng Jetson** → đèn `PC13` sáng báo mất Heartbeat sau `1s`, nhưng **STM32 vẫn tiếp tục báo động và gửi SMS độc lập**.

---

### 3.5. Xử lý sự cố khẩn cấp lúc bảo vệ (Plan B) & Vấn đáp trọng tâm

#### Xử lý nhanh nếu gặp sự cố tại phòng học
- **Không thấy cửa sổ `--show` hoặc giật qua `ssh -X`:** Bỏ `--show` để chạy mượt tuyệt đối trong terminal (hoặc cắm màn hình HDMI trực tiếp với `DISPLAY=:0`).
- **Camera bị đổi IP hoặc báo `Connection refused: 554`:** Chạy `ip neigh show dev eth0` lấy IP mới; đảm bảo RTSP trên App EZVIZ đã bật. Nếu Camera trục trặc hoàn toàn → chạy ngay `python3 ~/test_fall_e2e.py` chứng minh trọn bộ phần nhúng **Jetson SPI ↔ STM32 ↔ Còi/LED ↔ SIM 4G** + mở video quay sẵn trong `04_demos/`.
- **Phòng học kín sóng 4G yếu (`SYS` nháy nhanh mãi):** Đưa anten sát cửa sổ; nếu vẫn không có sóng thì demo trực tiếp AI + SPI + Còi/LED và chiếu video quay sẵn phần SMS/VoLTE.
- **Đang kêu còi muốn tắt gấp sau khi dừng Jetson:** Bấm nút `PB1` (chạm `PB1 → GND`), gọi nhỡ vào SIM, hoặc bấm nút **Reset** trên Bluepill.

#### 4 câu hỏi vấn đáp hay gặp nhất & Ý trả lời gọn
1. **Tại sao tách riêng Jetson Nano và STM32 thay vì cắm SIM/còi thẳng vào Jetson?**
   → Tách tầng xử lý AI (Linux dễ quá tải/treo) khỏi tầng cảnh báo an toàn thời gian thực; STM32 bare-metal có Watchdog `IWDG ~1s` và nguồn SIM riêng nên mất Jetson vẫn duy trì báo động và gửi SMS (`NFR-01`).
2. **Làm sao gửi lệnh AT cho SIM mất tới 15 giây mà không treo còi/LED hay bị Watchdog reset?**
   → Toàn bộ driver SIM (`drv_sim_at.c`) dùng **Sub-FSM bất đồng bộ + Ring Buffer ngắt UART** (100% non-blocking, không dùng `HAL_Delay`), vòng lặp `1 ms` nuôi `IWDG` liên tục và đạt chuẩn **MISRA-C:2012 (0 lỗi, 0 cảnh báo)**.
3. **Tại sao phải cấp nguồn `5V` vào cổng USB-C của bo SIM A7670C và giảm tốc độ chân `PA6` xuống `LOW`?**
   → Bo `A7670C VXT V2.1` chỉ tự boot sạch qua đường `USB_VBUS` (cần dòng đỉnh tới `~2A` nên dùng nguồn riêng `5V/2A`); còn chân `PA6 (MISO)` hạ sườn xung về `2 MHz` (`LOW`) để triệt dao động của IC đệm mức tự động `TI TXB0108` trên Header J41 của Jetson Nano, giúp SPI đạt `100% CRC_OK`.
4. **Số lạ gọi nhầm hoặc nhắn `"ACK"` có làm tắt báo động không?**
   → Không. Bộ phân tích URC trên STM32 chỉ chấp nhận `REMOTE_ACK` khi chuỗi `+CLIP:` (cuộc gọi VoLTE) hoặc `+CMT:` (SMS chứa `ACK`) khớp đúng **9 chữ số cuối của số điện thoại người thân**, rồi tự gửi `AT+CHUP` cúp máy.
