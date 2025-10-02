/**
 * @file quant_linear.h
 * @brief 양자화된 Linear 레이어
 */

#pragma once

#include "../quantization/observer.h"
#include "../quantization/fake_quantize.h"
#include "../quantization/packing.h"
#include <torch/torch.h>
#include <memory>

namespace qat {
namespace modules {

/**
 * @class QuantLinear
 * @brief QAT를 위한 Linear 레이어
 * 
 * 학습 모드: FakeQuantize를 사용하여 QAT 수행
 * 추론 모드: 실제 INT4/INT8로 양자화된 가중치 사용
 */
class QuantLinearImpl : public torch::nn::Module {
public:
    /**
     * @brief 생성자
     * @param in_features 입력 특징 수
     * @param out_features 출력 특징 수
     * @param bias Bias 사용 여부
     * @param nbits 양자화 비트 수
     * @param qscheme 양자화 스킴
     */
    QuantLinearImpl(
        int64_t in_features,
        int64_t out_features,
        bool bias = true,
        int nbits = 4,
        quantization::QScheme qscheme = quantization::QScheme::PER_CHANNEL_SYMMETRIC
    );

    /**
     * @brief Forward 패스
     * @param x 입력 텐서 [batch_size, in_features]
     * @return 출력 텐서 [batch_size, out_features]
     */
    torch::Tensor forward(torch::Tensor x);

    /**
     * @brief Calibration 시작 (Observer만 활성화)
     */
    void start_calibration();

    /**
     * @brief Calibration 완료 및 QAT 시작
     */
    void finish_calibration();

    /**
     * @brief 실제 양자화 변환 (학습 완료 후)
     * 
     * FP32 가중치를 INT4/INT8로 변환하고 패킹
     */
    void convert_to_quantized();

    /**
     * @brief 양자화 모드 확인
     */
    bool is_quantized() const { return is_quantized_; }

    /**
     * @brief 양자화 품질 메트릭 계산
     */
    std::map<std::string, double> get_quantization_metrics() const;

private:
    // 원본 Linear 레이어
    torch::nn::Linear linear_{nullptr};
    
    // FakeQuantize 모듈
    std::shared_ptr<quantization::FakeQuantize> weight_fake_quant_;
    std::shared_ptr<quantization::FakeQuantize> activation_fake_quant_;
    
    // 양자화 설정
    int nbits_;
    quantization::QScheme qscheme_;
    
    // 양자화된 가중치 (추론용)
    bool is_quantized_{false};
    std::unique_ptr<quantization::PackedInt4Tensor> quantized_weight_;
    
    // 메타데이터
    int64_t in_features_;
    int64_t out_features_;
};

TORCH_MODULE(QuantLinear);

}  // namespace modules
}  // namespace qat

