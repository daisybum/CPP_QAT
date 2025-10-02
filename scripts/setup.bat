@echo off
REM 프로젝트 초기 설정 스크립트 (Windows)

echo =========================================
echo CPP_QAT 프로젝트 초기 설정
echo =========================================

REM Python 환경 확인
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python이 설치되어 있지 않습니다.
    exit /b 1
)

echo Python version:
python --version

REM 가상 환경 생성
echo.
echo [1/5] Python 가상 환경 생성...
if not exist "venv" (
    python -m venv venv
    echo ✓ 가상 환경 생성 완료
) else (
    echo ✓ 가상 환경이 이미 존재합니다
)

REM 가상 환경 활성화
echo.
echo [2/5] 가상 환경 활성화...
call venv\Scripts\activate.bat

REM Python 패키지 설치
echo.
echo [3/5] Python 패키지 설치...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo ✓ 패키지 설치 완료

REM 디렉토리 생성
echo.
echo [4/5] 프로젝트 디렉토리 생성...
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "checkpoints" mkdir checkpoints
if not exist "logs" mkdir logs
if not exist "build" mkdir build
echo ✓ 디렉토리 생성 완료

REM LibTorch 확인
echo.
echo [5/5] LibTorch 확인...
if defined LIBTORCH_PATH (
    echo ✓ LibTorch 경로: %LIBTORCH_PATH%
) else (
    echo ⚠ LibTorch가 설정되지 않았습니다.
    echo    다음 단계를 수행하세요:
    echo    1. https://pytorch.org/ 에서 LibTorch 다운로드
    echo    2. 압축 해제 후 환경 변수 설정:
    echo       set LIBTORCH_PATH=C:\path\to\libtorch
)

echo.
echo =========================================
echo ✓ 설정 완료!
echo =========================================
echo.
echo 다음 명령어로 Phase 0 학습을 시작하세요:
echo   python python\phase0_baseline.py --config config\phase0_fp32.yaml
echo.

pause

