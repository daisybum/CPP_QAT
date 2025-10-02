# Cerebras-GPT-1.3B INT4 QAT 로드맵 검토 및 개선 제안서

## 📋 전체 평가

제공하신 로드맵은 **매우 체계적이고 포괄적**입니다. 기술적 세부사항, 구현 순서, 통합 전략이 잘 정리되어 있습니다. 다만 실제 구현 시 직면할 수 있는 몇 가지 **기술적 제약사항**과 **최신 베스트 프랙티스**를 반영한 개선안을 제안드립니다.

---

## 🔴 중대한 기술적 제약사항

### 1. PyTorch의 INT4 공식 지원 부재

**현재 상황:**
- PyTorch 2.x는 INT8 양자화를 공식 지원하지만, **INT4는 실험적 수준**
- `torch.ao.quantization`은 INT4 QAT를 직접 지원하지 않음
- CUDA 커널 수준에서 INT4 연산을 지원하는 하드웨어가 제한적 (A100/H100 이상)

**영향:**
- 모든 INT4 연산(FakeQuant, Observer, Packing)을 **완전히 커스텀 구현**해야 함
- TorchScript/ONNX 변환 시 표준 양자화 op로 매핑 불가능
- 추론 시 INT4 커널을 직접 작성하거나 외부 라이브러리(TensorRT, vLLM) 의존

**개선 제안:**
```
✅ 1단계: INT8 QAT를 먼저 LibTorch로 구현하여 파이프라인 검증
   - PyTorch 공식 Observer/FakeQuant 코드 참고 가능
   - TorchScript 변환 경로가 명확함
   
✅ 2단계: INT8 기반 위에 INT4 커스텀 구현 추가
   - INT8 인프라 재사용 (Observer 로직, DDP 통합 등)
   - INT4 특화 기능만 추가 구현
```

### 2. LibTorch C++의 제한된 고급 기능

**현재 상황:**
- `torch::autograd::Function`은 Python보다 **문서화/예제가 극히 부족**
- `torch::nn::Module::register_buffer`는 있지만 `register_parameter`의 동작이 Python과 미묘하게 다름
- DDP는 C++에서 사용 가능하지만, **커스텀 모듈의 gradient hook 처리**가 까다로움

**개선 제안:**
```cpp
// 잘못된 접근: 복잡한 autograd function을 C++로 직접 구현
struct FakeQuantFunction : torch::autograd::Function<FakeQuantFunction> {
    // Python처럼 쉽게 동작하지 않음 - 메모리 관리, grad 전파 이슈
};

// ✅ 권장 접근: 단순 forward + backward hook 사용
torch::Tensor fake_quantize_forward(torch::Tensor x, ...) {
    auto output = quantize_dequantize(x);
    if (x.requires_grad()) {
        output.register_hook([](torch::Tensor grad) {
            return grad;  // STE: gradient pass-through
        });
    }
    return output;
}
```

### 3. INT4 패킹 규격의 하드웨어 의존성

**문제점:**
- TensorRT의 INT4 패킹은 **GPU 아키텍처에 따라 다름**
- 2-in-1 byte 패킹이 CPU 학습에서는 오버헤드만 증가시킴
- DDP all-reduce 시 패킹된 텐서는 통신 불가 (unpacking 필요)

**개선 제안:**
```
학습 시 (QAT):
  ❌ 패킹하지 않음 - FP32 파라미터 + FakeQuant만 사용
  ✅ scale/zero_point만 저장하고 gradient 계산은 FP32로

추론 시 (변환 후):
  ✅ 학습 완료된 weight를 INT4로 패킹
  ✅ 타겟 하드웨어(TensorRT, vLLM)에 맞는 레이아웃 적용
```

---

## 🟡 구현 복잡도 개선 제안

### 4. Per-Channel Quantization의 DDP 동기화 이슈

**로드맵의 내용:**
> "DDP는 관찰자 통계가 모든 프로세스에서 동일하도록 all_reduce를 사용해야 한다"

**문제점:**
- Per-channel 모드에서는 **각 채널별 min/max 텐서**를 all-reduce해야 함
- DDP는 기본적으로 `nn.Parameter`만 동기화 (buffer는 수동 처리 필요)
- Observber 통계를 매 step마다 동기화하면 **통신 오버헤드 증가**

**개선 제안:**
```python
# 1안: Observer 통계를 주기적으로만 동기화 (예: 100 step마다)
if step % 100 == 0:
    for observer in model.observers:
        dist.all_reduce(observer.min_val, op=dist.ReduceOp.MIN)
        dist.all_reduce(observer.max_val, op=dist.ReduceOp.MAX)

# 2안: 통계 수집 단계 완료 후 한 번만 동기화
if step == warmup_steps:
    sync_all_observers(model)
    enable_fake_quantization(model)
```

### 5. Cerebras-GPT 아키텍처 특성 반영

**Cerebras-GPT 1.3B 특징:**
- GPT-2 스타일 아키텍처 (Layer Norm, GELU 활성화)
- Rotary Position Embedding (RoPE) 사용
- Multi-Head Attention에서 **QKV projection이 성능 핵심**

**개선 제안:**
```
우선순위 높은 양자화 대상:
  1. QKV projection (Linear) - 메모리/연산량의 60% 이상
  2. MLP의 up/down projection
  3. Output projection

양자화 제외 권장:
  ❌ LayerNorm의 weight/bias (FP32 유지)
  ❌ Embedding layer (정보 손실 큽)
  ❌ RoPE 계산 (수학적 정밀도 필요)
```

### 6. Small Dataset에서의 QAT 오버피팅 위험

**로드맵에서 누락된 부분:**
- 소규모 데이터셋에서는 양자화 노이즈가 **regularization으로 작용할 수도** 있지만, 동시에 **수렴을 방해**할 수도 있음

**개선 제안:**
```yaml
추가 전략:
  - Knowledge Distillation: FP32 teacher 모델 사용
    * QAT 학습 시 teacher의 logit과 student의 logit을 매칭
    * INT4 정보 손실을 teacher가 보정
    
  - Progressive Quantization:
    * 0~50% steps: FP32 학습
    * 50~75%: INT8 QAT
    * 75~100%: INT4 QAT
    * 단계별로 비트수를 줄여 안정성 확보
    
  - Layer-wise Sensitivity Analysis:
    * 각 레이어를 개별적으로 양자화하여 정확도 영향 측정
    * 민감한 레이어는 INT8 유지, 둔감한 레이어만 INT4 적용
```

---

## 🟢 구현 우선순위 재조정

### 원래 로드맵 순서:
1. 환경 구성
2. QAT 모듈 설계 (Observer, FakeQuant, INT4 패킹)
3. 학습 루프
4. 모델 변환
5. 성능 최적화

### ✅ 권장 순서 (위험 감소):

```mermaid
graph TD
    A[1. Baseline 구축] --> B[2. INT8 QAT 검증]
    B --> C[3. INT4 핵심 모듈]
    C --> D[4. 단계적 통합]
    D --> E[5. 최적화]
    
    A1[FP32 파인튜닝<br/>PyTorch] --> A
    A2[정확도 기준 설정<br/>예: Perplexity 15.0] --> A
    
    B1[INT8 QAT Python] --> B
    B2[C++ INT8 포팅] --> B
    B3[DDP/AMP 검증] --> B
    
    C1[INT4 Observer] --> C
    C2[INT4 FakeQuant] --> C
    C3[단위 테스트] --> C
    
    D1[단일 Linear QAT] --> D
    D2[전체 모델 QAT] --> D
    D3[정확도 분석] --> D
```

**이유:**
- **위험 분산**: 각 단계가 독립적으로 검증 가능
- **조기 실패 감지**: INT8에서 실패하면 INT4로 진행 안 함
- **학습 곡선**: Python → C++ 포팅이 처음부터 C++ 구현보다 쉬움

---

## 🔧 구체적 구현 개선안

### 7. Observer 설계 개선

**로드맵의 설계:**
```cpp
class MyPerChannelObserver {
    torch::Tensor min_val;
    torch::Tensor max_val;
    void update(torch::Tensor x);
    std::pair<torch::Tensor, torch::Tensor> calculate_qparams();
};
```

**개선안:**
```cpp
class PerChannelObserver : public torch::nn::Module {
public:
    PerChannelObserver(
        int64_t channel_axis = 0,
        torch::Dtype dtype = torch::kQInt4x2,  // INT4 표시
        QScheme qscheme = QScheme::per_channel_symmetric
    );
    
    // forward는 통계만 수집, 값은 변경 안 함
    torch::Tensor forward(torch::Tensor x);
    
    // QAT 준비 완료 시 호출
    void calculate_qparams();
    
    // Getter
    torch::Tensor get_scale() const { return scale_; }
    torch::Tensor get_zero_point() const { return zero_point_; }
    
    // DDP 동기화용
    void sync_statistics();
    
private:
    // register_buffer로 체크포인트에 자동 저장
    torch::Tensor min_val_{nullptr};
    torch::Tensor max_val_{nullptr};
    torch::Tensor scale_{nullptr};
    torch::Tensor zero_point_{nullptr};
    
    int64_t channel_axis_;
    int64_t num_batches_tracked_{0};
    double averaging_constant_{0.01};  // moving average
    
    // 수치 안정성
    static constexpr float eps_ = 1e-12;
};

// 핵심 로직
void PerChannelObserver::calculate_qparams() {
    // Symmetric quantization: zero_point = 0
    // scale = max(abs(min_val), abs(max_val)) / (2^(nbits-1) - 1)
    
    auto qmin = -(1 << (nbits_ - 1));
    auto qmax = (1 << (nbits_ - 1)) - 1;  // INT4: -8 ~ 7
    
    auto abs_max = torch::maximum(
        torch::abs(min_val_), 
        torch::abs(max_val_)
    );
    
    scale_ = abs_max / static_cast<float>(qmax);
    scale_ = torch::clamp(scale_, eps_, 1e4);  // 수치 폭발 방지
    zero_point_ = torch::zeros_like(scale_, torch::kInt32);
}
```

### 8. FakeQuantize + STE 통합 구현

**개선된 구현:**
```cpp
class FakeQuantize : public torch::nn::Module {
public:
    FakeQuantize(
        std::shared_ptr<Observer> observer,
        int nbits = 4,
        bool is_symmetric = true
    );
    
    torch::Tensor forward(torch::Tensor x);
    
    void enable_observer() { observer_enabled_ = true; }
    void disable_observer() { observer_enabled_ = false; }
    void enable_fake_quant() { fake_quant_enabled_ = true; }
    void disable_fake_quant() { fake_quant_enabled_ = false; }
    
private:
    std::shared_ptr<Observer> observer_;
    int nbits_;
    bool is_symmetric_;
    bool observer_enabled_{true};
    bool fake_quant_enabled_{false};
    
    // STE 적용된 양자화 함수
    torch::Tensor fake_quantize_impl(
        torch::Tensor x,
        torch::Tensor scale,
        torch::Tensor zero_point
    );
};

torch::Tensor FakeQuantize::forward(torch::Tensor x) {
    // Phase 1: 통계 수집만
    if (observer_enabled_) {
        observer_->forward(x);
    }
    
    // Phase 2: Fake quantization 적용
    if (!fake_quant_enabled_) {
        return x;  // Pass-through
    }
    
    auto scale = observer_->get_scale();
    auto zero_point = observer_->get_zero_point();
    
    // STE가 내장된 양자화
    return fake_quantize_impl(x, scale, zero_point);
}

torch::Tensor FakeQuantize::fake_quantize_impl(
    torch::Tensor x,
    torch::Tensor scale,
    torch::Tensor zero_point
) {
    // Per-channel인 경우 broadcasting 처리
    auto scale_expanded = scale.view({-1, 1});  // [C, 1]
    auto zp_expanded = zero_point.view({-1, 1});
    
    // Forward: quantize + dequantize
    auto qmin = -(1 << (nbits_ - 1));
    auto qmax = (1 << (nbits_ - 1)) - 1;
    
    auto x_scaled = x / scale_expanded + zp_expanded;
    auto x_rounded = torch::round(x_scaled);  // 미분 불가
    auto x_clamped = torch::clamp(x_rounded, qmin, qmax);  // 미분 불가
    auto x_dequant = (x_clamped - zp_expanded) * scale_expanded;
    
    // STE: backward 시 gradient를 x_dequant → x로 직접 전달
    // PyTorch는 round/clamp를 통과한 gradient를 자동으로 처리
    // (실제로는 round의 gradient = 1, clamp는 범위 내면 1)
    
    // 추가 최적화: quantization error 기록
    if (training()) {
        auto quant_error = torch::abs(x_dequant - x).mean().item<float>();
        // 로깅 또는 텐서보드 기록
    }
    
    return x_dequant;
}
```

### 9. QuantLinear 모듈 설계

**개선된 설계:**
```cpp
class QuantLinear : public torch::nn::Module {
public:
    QuantLinear(
        int64_t in_features,
        int64_t out_features,
        bool bias = true,
        int nbits = 4
    );
    
    torch::Tensor forward(torch::Tensor x);
    
    // QAT 단계 제어
    void start_calibration();
    void finish_calibration();
    
    // 실제 양자화 변환
    void convert_to_quantized();
    
private:
    torch::nn::Linear linear_{nullptr};
    std::shared_ptr<FakeQuantize> weight_fake_quant_;
    std::shared_ptr<FakeQuantize> activation_fake_quant_;
    
    // 변환 후 양자화 weight (추론용)
    torch::Tensor quantized_weight_{nullptr};
    torch::Tensor weight_scale_{nullptr};
    torch::Tensor weight_zero_point_{nullptr};
};

TORCH_MODULE(QuantLinear);

torch::Tensor QuantLinear::forward(torch::Tensor x) {
    // Activation quantization
    auto x_quant = activation_fake_quant_->forward(x);
    
    // Weight quantization
    auto weight = linear_->weight;
    auto weight_quant = weight_fake_quant_->forward(weight);
    
    // Linear 연산 (FP32 연산이지만 quantized 분포 시뮬레이션)
    return torch::nn::functional::linear(
        x_quant,
        weight_quant,
        linear_->bias
    );
}

void QuantLinear::convert_to_quantized() {
    // 학습 완료 후 호출: weight를 실제 INT4로 변환
    auto weight = linear_->weight;
    auto scale = weight_fake_quant_->observer_->get_scale();
    auto zp = weight_fake_quant_->observer_->get_zero_point();
    
    // INT4로 양자화
    auto weight_int = torch::round(weight / scale + zp);
    weight_int = torch::clamp(weight_int, -8, 7);
    
    // INT4 패킹 (2개를 1 byte로)
    quantized_weight_ = pack_int4_weights(weight_int);
    weight_scale_ = scale;
    weight_zero_point_ = zp;
    
    // 원본 weight 제거하여 메모리 절약
    linear_->weight = torch::Tensor();  // 비우기
}
```

---

## 🚀 추가 고려사항

### 10. GPU 메모리 관리

**문제:**
- QAT 중에는 FP32 파라미터 + scale/zp + optimizer state가 모두 메모리에 상주
- 1.3B 모델 × FP32 = 5.2GB, optimizer state(Adam) = 10.4GB → **총 15.6GB**
- DDP에서는 각 GPU가 전체 모델을 복제

**해결책:**
```yaml
옵션 1: ZeRO Optimizer (DeepSpeed)
  - Stage 1: optimizer state를 GPU들에 샤딩
  - Stage 2: gradient도 샤딩
  - C++에서는 DeepSpeed C++ API 사용
  
옵션 2: Gradient Checkpointing
  - Transformer 레이어의 activation을 재계산
  - 메모리 50% 절감, 속도 20% 저하
  - torch::autograd::checkpoint 사용
  
옵션 3: CPU Offloading
  - Observer 통계를 CPU 메모리에 저장
  - 필요 시에만 GPU로 전송
```

### 11. 디버깅 도구 추가

**로드맵에 추가할 항목:**
```cpp
// 양자화 품질 모니터링 클래스
class QuantizationMonitor {
public:
    void log_layer_statistics(
        const std::string& layer_name,
        torch::Tensor original,
        torch::Tensor quantized
    ) {
        auto snr = calculate_snr(original, quantized);
        auto mse = torch::mse_loss(original, quantized);
        
        std::cout << layer_name 
                  << " SNR: " << snr.item<float>() << " dB"
                  << " MSE: " << mse.item<float>() << std::endl;
    }
    
    torch::Tensor calculate_snr(torch::Tensor x, torch::Tensor x_q) {
        auto signal_power = torch::mean(torch::square(x));
        auto noise_power = torch::mean(torch::square(x - x_q));
        return 10 * torch::log10(signal_power / (noise_power + 1e-10));
    }
    
    // Scale 분포 시각화 (텐서보드)
    void log_scale_distribution(
        const std::string& layer_name,
        torch::Tensor scale
    );
};

// 사용 예:
QuantizationMonitor monitor;
for (auto& [name, module] : model->named_modules()) {
    if (auto* qlinear = module->as<QuantLinear>()) {
        monitor.log_layer_statistics(
            name,
            qlinear->linear_->weight,
            qlinear->weight_fake_quant_->forward(qlinear->linear_->weight)
        );
    }
}
```

### 12. 테스트 전략

**단위 테스트 체크리스트:**
```cpp
// tests/test_observer.cpp
TEST(ObserverTest, PerChannelMinMaxTracking) {
    auto obs = PerChannelObserver(/*channel_axis=*/0, /*nbits=*/4);
    auto x = torch::randn({4, 8});  // 4 channels
    
    obs.forward(x);
    obs.calculate_qparams();
    
    auto scale = obs.get_scale();
    EXPECT_EQ(scale.size(0), 4);  // 채널당 scale
    EXPECT_TRUE(torch::all(scale > 0).item<bool>());
}

TEST(FakeQuantTest, SymmetricQuantizationAccuracy) {
    auto x = torch::linspace(-10, 10, 100);
    auto scale = torch::tensor({1.25});  // 10 / 8 (INT4 range)
    auto zp = torch::zeros({1}, torch::kInt32);
    
    auto fq = FakeQuantize(/*nbits=*/4, /*symmetric=*/true);
    auto x_q = fq.fake_quantize_impl(x, scale, zp);
    
    // INT4 range 확인: -10~10이 -8~7로 클램핑되어야 함
    EXPECT_NEAR(x_q.min().item<float>(), -10.0, 1e-3);
    EXPECT_NEAR(x_q.max().item<float>(), 8.75, 1e-3);  // 7 * 1.25
}

TEST(PackingTest, INT4PackUnpackRoundTrip) {
    auto weights = torch::randint(-8, 8, {128}, torch::kInt8);
    
    auto packed = pack_int4_weights(weights);
    EXPECT_EQ(packed.numel(), 64);  // 128 / 2
    
    auto unpacked = unpack_int4_weights(packed);
    EXPECT_TRUE(torch::allclose(weights, unpacked));
}
```

---

## 📊 성능 예상 및 목표 설정

### Baseline 설정
```yaml
FP32 Fine-tuning (목표):
  - Perplexity: < 15.0
  - Training Time: 10 hours (4x A100)
  - Model Size: 5.2 GB
  - Inference Speed: 50 tokens/sec

INT8 QAT (중간 목표):
  - Perplexity: < 16.0 (FP32 대비 +1.0 허용)
  - Training Time: 12 hours (+20%)
  - Model Size: 1.3 GB (4× 감소)
  - Inference Speed: 80 tokens/sec (+60%)

INT4 QAT (최종 목표):
  - Perplexity: < 18.0 (FP32 대비 +3.0 허용)
  - Training Time: 15 hours (+50%)
  - Model Size: 650 MB (8× 감소)
  - Inference Speed: 120 tokens/sec (+140%)
```

### 실패 조건 (중단 기준)
```
❌ INT8 QAT에서 Perplexity > 20.0
   → 데이터셋이 너무 작거나 학습 설정 문제

❌ INT4 QAT에서 loss가 발산
   → Observer 통계 오류 또는 gradient 문제

❌ DDP 학습 시 GPU 간 loss 불일치 > 5%
   → Observer 동기화 실패
```

---

## 🎯 수정된 로드맵 (권장안)

### Phase 0: 사전 검증 (1주)
- [ ] FP32 baseline 학습 (Python PyTorch)
- [ ] 데이터셋 품질 확인 및 전처리
- [ ] 정확도 메트릭 정의

### Phase 1: INT8 QAT (Python) (2주)
- [ ] PyTorch 공식 QAT API로 INT8 학습
- [ ] 정확도 손실 < 10% 확인
- [ ] 학습 안정성 검증

### Phase 2: LibTorch 기반 구조 (2주)
- [ ] C++ 프로젝트 환경 구성
- [ ] DDP/AMP 통합 검증
- [ ] INT8 Observer/FakeQuant C++ 포팅

### Phase 3: INT4 핵심 구현 (3주)
- [ ] INT4 Observer 구현 + 단위 테스트
- [ ] INT4 FakeQuant + STE 구현
- [ ] 패킹/언패킹 로직 구현

### Phase 4: 전체 통합 (2주)
- [ ] Cerebras-GPT 모델에 QuantLinear 적용
- [ ] 학습 루프 구현
- [ ] 체크포인트 저장/로드

### Phase 5: 최적화 및 검증 (2주)
- [ ] 정확도 분석 및 튜닝
- [ ] TorchScript/ONNX 변환
- [ ] 추론 성능 벤치마크

**총 소요 시간: 12주 (3개월)**

---

## 📚 참고 자료 업데이트

### 추가로 참고할 리소스:

1. **PyTorch Quantization 공식 문서**
   - https://pytorch.org/docs/stable/quantization.html
   - FX Graph Mode Quantization 튜토리얼

2. **실제 구현 예제**
   - NVIDIA PyTorch Quantization Toolkit
   - Meta의 torchao (INT4 구현 포함)
   - vLLM의 양자화 커널

3. **학술 논문**
   - LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
   - GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
   - SmoothQuant: Accurate and Efficient Post-Training Quantization

4. **C++ 구현 참고**
   - llama.cpp (INT4 추론 구현)
   - GGML 양자화 포맷
   - TensorRT INT4 샘플 코드

---

## 🏁 결론

**원래 로드맵의 강점:**
✅ 체계적인 단계 구성  
✅ 기술적 세부사항의 정확성  
✅ 포괄적인 고려사항

**개선이 필요한 부분:**
⚠️ INT4의 기술적 제약사항 과소평가  
⚠️ 구현 복잡도와 위험 관리 부족  
⚠️ 단계적 검증 전략 미흡

**최종 권장사항:**
1. **INT8 QAT를 먼저 완성**하여 파이프라인 검증
2. **Python 프로토타입을 C++로 포팅**하는 전략 (처음부터 C++ X)
3. **단계별 실패 조건**을 명확히 정의하고 조기 중단 가능하도록
4. **혼합 정밀도 전략** (중요 레이어는 INT8, 나머지만 INT4)
5. **외부 추론 엔진**(TensorRT, vLLM)과의 호환성을 초기부터 고려

이 개선안을 반영하면 프로젝트 성공 가능성을 크게 높일 수 있을 것입니다.

