/**
 * @file fake_quantize.h
 * @brief FakeQuantize 모듈 - QAT를 위한 양자화 시뮬레이션
 * 
 * Forward 패스에서 양자화/역양자화를 수행하고,
 * Backward 패스에서는 Straight-Through Estimator(STE)를 사용합니다.
 */

#pragma once

#include "observer.h"
#include <torch/torch.h>
#include <memory>

namespace qat {
namespace quantization {

/**
 * @class FakeQuantize
 * @brief Fake quantization 모듈
 * 
 * QAT 학습 중에 양자화 효과를 시뮬레이션합니다.
 * - Phase 1 (calibration): Observer만 활성화하여 통계 수집
 * - Phase 2 (training): Fake quantization 활성화하여 QAT 수행
 */
class FakeQuantize : public torch::nn::Module {
public:
    /**
     * @brief 생성자
     * @param observer Observer 인스턴스
     * @param nbits 양자화 비트 수
     * @param qscheme 양자화 스킴
     */
    FakeQuantize(
        std::shared_ptr<ObserverBase> observer,
        int nbits = 8,
        QScheme qscheme = QScheme::PER_TENSOR_SYMMETRIC
    );

    /**
     * @brief Forward 패스
     * @param x 입력 텐서
     * @return Fake quantized 텐서
     */
    torch::Tensor forward(torch::Tensor x);

    /**
     * @brief Observer 활성화/비활성화
     */
    void enable_observer() { observer_enabled_ = true; }
    void disable_observer() { observer_enabled_ = false; }
    bool is_observer_enabled() const { return observer_enabled_; }

    /**
     * @brief Fake quantization 활성화/비활성화
     */
    void enable_fake_quant() { fake_quant_enabled_ = true; }
    void disable_fake_quant() { fake_quant_enabled_ = false; }
    bool is_fake_quant_enabled() const { return fake_quant_enabled_; }

    /**
     * @brief Calibration 완료 (Observer 통계 고정)
     */
    void finish_calibration();

    /**
     * @brief Observer 접근
     */
    std::shared_ptr<ObserverBase> get_observer() { return observer_; }

    /**
     * @brief Scale과 zero-point 가져오기
     */
    std::pair<torch::Tensor, torch::Tensor> get_qparams() const;

private:
    /**
     * @brief Fake quantization 구현 (STE 포함)
     * @param x 입력 텐서
     * @param scale Scale 텐서
     * @param zero_point Zero-point 텐서
     * @return Quantized-dequantized 텐서
     */
    torch::Tensor fake_quantize_impl(
        torch::Tensor x,
        torch::Tensor scale,
        torch::Tensor zero_point
    );

    std::shared_ptr<ObserverBase> observer_;  ///< Observer 인스턴스
    int nbits_;                                ///< 비트 수
    QScheme qscheme_;                          ///< 양자화 스킴
    bool observer_enabled_;                    ///< Observer 활성화 여부
    bool fake_quant_enabled_;                  ///< Fake quant 활성화 여부
    
    int64_t qmin_;  ///< 양자화 최소값
    int64_t qmax_;  ///< 양자화 최대값
};

/**
 * @class FakeQuantizeFunction
 * @brief Fake quantization을 위한 custom autograd function
 * 
 * Forward: quantize + dequantize
 * Backward: Straight-through estimator (gradient pass-through)
 */
class FakeQuantizeFunction : public torch::autograd::Function<FakeQuantizeFunction> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        torch::Tensor x,
        torch::Tensor scale,
        torch::Tensor zero_point,
        int64_t qmin,
        int64_t qmax,
        bool per_channel = false,
        int64_t channel_axis = 0
    );

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::tensor_list grad_outputs
    );
};

}  // namespace quantization
}  // namespace qat

