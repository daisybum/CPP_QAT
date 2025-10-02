#!/bin/bash
# 프로젝트 초기 설정 스크립트 (Linux/Mac)

set -e

echo "========================================="
echo "CPP_QAT 프로젝트 초기 설정"
echo "========================================="

# Python 환경 확인
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3가 설치되어 있지 않습니다."
    exit 1
fi

echo "Python version:"
python3 --version

# 가상 환경 생성
echo ""
echo "[1/5] Python 가상 환경 생성..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ 가상 환경 생성 완료"
else
    echo "✓ 가상 환경이 이미 존재합니다"
fi

# 가상 환경 활성화
echo ""
echo "[2/5] 가상 환경 활성화..."
source venv/bin/activate

# Python 패키지 설치
echo ""
echo "[3/5] Python 패키지 설치..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ 패키지 설치 완료"

# 디렉토리 생성
echo ""
echo "[4/5] 프로젝트 디렉토리 생성..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p checkpoints
mkdir -p logs
mkdir -p build
echo "✓ 디렉토리 생성 완료"

# LibTorch 확인
echo ""
echo "[5/5] LibTorch 확인..."
if [ -d "$LIBTORCH_PATH" ]; then
    echo "✓ LibTorch 경로: $LIBTORCH_PATH"
else
    echo "⚠ LibTorch가 설정되지 않았습니다."
    echo "   다음 단계를 수행하세요:"
    echo "   1. https://pytorch.org/ 에서 LibTorch 다운로드"
    echo "   2. 압축 해제 후 환경 변수 설정:"
    echo "      export LIBTORCH_PATH=/path/to/libtorch"
fi

echo ""
echo "========================================="
echo "✓ 설정 완료!"
echo "========================================="
echo ""
echo "다음 명령어로 Phase 0 학습을 시작하세요:"
echo "  python python/phase0_baseline.py --config config/phase0_fp32.yaml"
echo ""

