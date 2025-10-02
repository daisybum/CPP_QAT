# 🚀 빠른 시작 가이드

## 1️⃣ 환경 설정

### Windows

```powershell
# 1. 저장소 클론 (이미 완료)
cd C:\Projects\CPP_QAT

# 2. 초기 설정 스크립트 실행
.\scripts\setup.bat

# 3. 가상 환경 활성화
.\venv\Scripts\activate
```

### Linux/Mac

```bash
# 1. 저장소 클론 (이미 완료)
cd /path/to/CPP_QAT

# 2. 초기 설정 스크립트 실행
chmod +x scripts/setup.sh
./scripts/setup.sh

# 3. 가상 환경 활성화
source venv/bin/activate
```

## 2️⃣ Phase 0: FP32 Baseline 학습

### 데이터셋 준비

```bash
# WikiText-2 데이터셋은 자동으로 다운로드됩니다
# 커스텀 데이터셋을 사용하려면 config/phase0_fp32.yaml 수정
```

### 학습 실행 (단일 GPU)

```bash
python python/phase0_baseline.py --config config/phase0_fp32.yaml
```

### 학습 실행 (멀티 GPU - DDP)

```bash
# Windows (PowerShell)
$env:MASTER_ADDR = "localhost"
$env:MASTER_PORT = "29500"
$env:WORLD_SIZE = "2"

# GPU 0
$env:RANK = "0"
$env:LOCAL_RANK = "0"
python python/phase0_baseline.py --config config/phase0_fp32.yaml --local_rank 0

# 다른 터미널에서 GPU 1
$env:RANK = "1"
$env:LOCAL_RANK = "1"
python python/phase0_baseline.py --config config/phase0_fp32.yaml --local_rank 1
```

```bash
# Linux/Mac
python -m torch.distributed.launch \
    --nproc_per_node=2 \
    python/phase0_baseline.py \
    --config config/phase0_fp32.yaml
```

## 3️⃣ 학습 모니터링

### TensorBoard

```bash
tensorboard --logdir logs/phase0_fp32
# 브라우저에서 http://localhost:6006 열기
```

### Weights & Biases

```bash
# .env 파일에 API 키 설정
echo "WANDB_API_KEY=your_api_key" > .env

# config/phase0_fp32.yaml에서 W&B 설정
# wandb_project: "cpp_qat"
# wandb_run_name: "phase0_fp32_baseline"
```

## 4️⃣ 체크포인트 확인

```bash
# 체크포인트 디렉토리
ls checkpoints/phase0_fp32/

# 출력 예시:
# checkpoint_epoch_1.pt
# checkpoint_epoch_2.pt
# checkpoint_epoch_3.pt
# best_model.pt  ← 최고 성능 모델
```

## 5️⃣ 평가 및 분석

```python
# Python 인터프리터에서
import torch
from transformers import AutoModelForCausalLM

# 모델 로드
checkpoint = torch.load("checkpoints/phase0_fp32/best_model.pt")
print(f"Epoch: {checkpoint['epoch']}")
print(f"Perplexity: {checkpoint['metrics']['eval/perplexity']:.2f}")
print(f"Loss: {checkpoint['metrics']['eval/loss']:.4f}")
```

## 6️⃣ C++ 빌드 (Phase 2 이후)

### LibTorch 다운로드

1. https://pytorch.org/get-started/locally/ 접속
2. PyTorch Build: Stable
3. Your OS: Windows/Linux/Mac
4. Package: LibTorch
5. Language: C++/Java
6. Compute Platform: CUDA 11.8 (또는 CPU)
7. Download 버튼 클릭

### 빌드 (Windows)

```powershell
# LibTorch 경로 설정
$env:LIBTORCH_PATH = "C:\path\to\libtorch"

# CMake 구성
mkdir build
cd build
cmake -DCMAKE_PREFIX_PATH=$env:LIBTORCH_PATH -G "Visual Studio 17 2022" ..

# 빌드
cmake --build . --config Release

# 실행
.\Release\cpp_qat_train.exe
```

### 빌드 (Linux/Mac)

```bash
# LibTorch 경로 설정
export LIBTORCH_PATH=/path/to/libtorch

# CMake 구성
mkdir build
cd build
cmake -DCMAKE_PREFIX_PATH=$LIBTORCH_PATH ..

# 빌드
make -j$(nproc)

# 실행
./cpp_qat_train
```

## 7️⃣ 테스트 실행

### Python 테스트

```bash
pytest python/tests/ -v
```

### C++ 테스트

```bash
cd build
ctest --output-on-failure
```

## 🔧 문제 해결

### CUDA Out of Memory

```yaml
# config/phase0_fp32.yaml 수정
training:
  per_device_train_batch_size: 2  # 4 → 2로 감소
  gradient_accumulation_steps: 16  # 8 → 16으로 증가
  
hardware:
  gradient_checkpointing: true  # 메모리 절약 활성화
```

### 학습이 너무 느림

```yaml
# 데이터 샘플 수 제한 (디버깅용)
data:
  max_train_samples: 1000
  max_eval_samples: 500

# Fast dev run (1 epoch만)
debug:
  fast_dev_run: true
```

### LibTorch 빌드 오류

```bash
# CUDA 버전 확인
nvidia-smi  # Driver 버전 확인

# PyTorch 버전과 LibTorch 버전 일치 확인
python -c "import torch; print(torch.__version__)"
# 예: 2.1.0+cu118

# 동일한 버전의 LibTorch 다운로드
```

## 📊 예상 결과 (Phase 0)

### 하드웨어 사양
- GPU: NVIDIA RTX 4090 (24GB)
- CPU: Intel i9-13900K
- RAM: 64GB

### 성능 지표
```
Dataset: WikiText-2
Model: Cerebras-GPT-1.3B (FP32)
Batch Size: 4 (effective: 32 with grad accum)
Max Seq Length: 1024

Training Time: ~6 hours (3 epochs)
Best Perplexity: ~14.5
Model Size: 5.2GB
GPU Memory: ~18GB
```

## 📚 다음 단계

Phase 0 완료 후:

1. **Phase 1**: INT8 QAT (Python)
   ```bash
   python python/phase1_int8_qat.py --config config/phase1_int8_qat.yaml
   ```

2. **Phase 2**: C++ 포팅 시작
   - Observer 구현
   - FakeQuantize 구현
   - 단위 테스트

3. **Phase 3-5**: INT4 구현 및 최적화

자세한 내용은 [README.md](./README.md) 및 [ROADMAP_REVIEW.md](./ROADMAP_REVIEW.md)를 참조하세요.

