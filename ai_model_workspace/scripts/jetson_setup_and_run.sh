#!/usr/bin/env bash
# ==============================================================================
# Script bien dich TensorRT FP16 va chay pipeline AI tren Jetson Nano 4GB
# Cau hinh bo mach: t210ref | L4T R32.7.5 (JetPack 4.6.5) | Python 3.6.9
# OpenCV 4.1.1 (GStreamer: YES) | /dev/spidev0.0 | spidev
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ONNX_MODEL="${WS_ROOT}/models/weights/yolov8n-pose-gen3-ft.onnx"
TRT_ENGINE="${WS_ROOT}/models/weights/yolov8n-pose-gen3-ft.engine"
TRTEXEC_BIN="/usr/src/tensorrt/bin/trtexec"

echo "=== [1/4] BẬT CHẾ ĐỘ HIỆU NĂNG MAXN (10W) & QUẠT TẢN NHIỆT ==="
# Lưu ý: Chỉ chạy MAXN 10W khi cấp nguồn giắc tròn 5V-4A (đã cắm Jumper J48)
if command -v nvpmodel >/dev/null 2>&1; then
    sudo nvpmodel -m 0 || true
    sudo jetson_clocks || true
    nvpmodel -q || true
fi
if [ -w /sys/devices/pwm-fan/target_pwm ]; then
    echo 180 | sudo tee /sys/devices/pwm-fan/target_pwm >/dev/null || true
fi

echo "=== [2/4] BIÊN DỊCH ONNX (IR=7, OPSET=12) -> TENSORRT 8.2 FP16 ENGINE ==="
if [ ! -f "${TRT_ENGINE}" ]; then
    if [ ! -x "${TRTEXEC_BIN}" ]; then
        echo "[LOI] Khong tim thay ${TRTEXEC_BIN}. Kiem tra lai TensorRT tren JetPack 4.6.5!"
        exit 1
    fi
    "${TRTEXEC_BIN}" \
        --onnx="${ONNX_MODEL}" \
        --saveEngine="${TRT_ENGINE}" \
        --fp16 \
        --workspace=1024
    echo "[OK] Da bien dich xong: ${TRT_ENGINE}"
else
    echo "[OK] Da co san file engine FP16: ${TRT_ENGINE}"
fi

echo "=== [3/4] KIỂM TRA NHANH CÚ PHÁP PYTHON 3.6.9 & CỔNG /dev/spidev0.0 ==="
ls -l /dev/spidev0.0
python3 -c "
import sys
sys.path.insert(0, '${WS_ROOT}')
from src.config_loader import load_fall_ai_config
from src.online_fall_engine import OnlineUnifiedFallEngine
cfg = load_fall_ai_config()
eng = OnlineUnifiedFallEngine(cfg)
print('[OK] Python', sys.version.split()[0], '| OnlineUnifiedFallEngine nap thanh cong 0 can PyTorch!')
"

echo "=== [4/4] SẴN SÀNG CHẠY TRỰC TIẾP VỚI CAMERA EZVIZ C6N PRO 2K & STM32F103 ==="
if [ "${1:-}" != "" ] && [ "${2:-}" != "" ]; then
    CAM_IP="$1"
    VERIFY_CODE="$2"
    shift 2
    echo "Dang ket noi RTSP EZVIZ (${CAM_IP}) qua GStreamer NVDEC + TensorRT FP16 (ctypes libcudart) + /dev/spidev0.0..."
    python3 -B "${WS_ROOT}/src/pipeline_runner.py" \
        --ezviz-ip "${CAM_IP}" \
        --ezviz-code "${VERIFY_CODE}" \
        --weights "${TRT_ENGINE}" \
        --edge-runtime \
        --hw-spi \
        "$@"
else
    echo "De chay thuc te voi Camera EZVIZ va STM32, go lenh:"
    echo "  bash scripts/jetson_setup_and_run.sh <IP_CAMERA_EZVIZ> <MA_6_CHU_DAY_CAM> [--show] [--t-lie 2.5]"
    echo "De click chuot chon nhanh vung giuong (Bed ROI) truoc khi chay:"
    echo "  bash scripts/jetson_setup_and_run.sh <IP_CAMERA_EZVIZ> <MA_6_CHU_DAY_CAM> --pick-bed-roi"
fi
