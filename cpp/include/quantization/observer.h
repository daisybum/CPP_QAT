/**
 * @file observer.h
 * @brief Observer 클래스 - 양자화를 위한 통계 수집
 * 
 * Per-tensor 및 per-channel 양자화를 위한 min/max 추적 및
 * scale/zero-point 계산을 담당합니다.
 */

#pragma once

#include <torch/torch.h>
#include <memory>
#include <string>

namespace qat {
namespace quantization {

/**
 * @enum QScheme
 * @brief 양자화 스킴
 */
enum class QScheme {
    PER_TENSOR_AFFINE,       ///< Per-tensor 비대칭 양자화
    PER_TENSOR_SYMMETRIC,    ///< Per-tensor 대칭 양자화
    PER_CHANNEL_AFFINE,      ///< Per-channel 비대칭 양자화
    PER_CHANNEL_SYMMETRIC,   ///< Per-channel 대칭 양자화
};

/**
 * @class ObserverBase
 * @brief Observer 기본 클래스
 */
class ObserverBase : public torch::nn::Module {
public:
    ObserverBase(
        int nbits = 8,
        QScheme qscheme = QScheme::PER_TENSOR_SYMMETRIC,
        torch::Dtype dtype = torch::kFloat32
    );

    virtual ~ObserverBase() = default;

    /**
     * @brief 입력 텐서에서 통계 수집
     * @param x 입력 텐서
     * @return 입력을 그대로 반환 (pass-through)
     */
    virtual torch::Tensor forward(torch::Tensor x) = 0;

    /**
     * @brief 수집된 통계로부터 scale과 zero-point 계산
     */
    virtual void calculate_qparams() = 0;

    /**
     * @brief Scale 텐서 반환
     */
    torch::Tensor get_scale() const { return scale_; }

    /**
     * @brief Zero-point 텐서 반환
     */
    torch::Tensor get_zero_point() const { return zero_point_; }

    /**
     * @brief 통계 초기화
     */
    virtual void reset() = 0;

    /**
     * @brief Observer 활성화 여부
     */
    void enable() { enabled_ = true; }
    void disable() { enabled_ = false; }
    bool is_enabled() const { return enabled_; }

protected:
    int nbits_;                    ///< 양자화 비트 수
    QScheme qscheme_;              ///< 양자화 스킴
    torch::Dtype dtype_;           ///< 데이터 타입
    bool enabled_;                 ///< Observer 활성화 여부
    
    torch::Tensor scale_;          ///< 계산된 scale
    torch::Tensor zero_point_;     ///< 계산된 zero-point
    
    static constexpr float eps_ = 1e-12f;  ///< 수치 안정성을 위한 epsilon
};

/**
 * @class MinMaxObserver
 * @brief Per-tensor min-max observer
 */
class MinMaxObserver : public ObserverBase {
public:
    MinMaxObserver(
        int nbits = 8,
        QScheme qscheme = QScheme::PER_TENSOR_SYMMETRIC,
        torch::Dtype dtype = torch::kFloat32
    );

    torch::Tensor forward(torch::Tensor x) override;
    void calculate_qparams() override;
    void reset() override;

private:
    torch::Tensor min_val_;  ///< 관측된 최소값
    torch::Tensor max_val_;  ///< 관측된 최대값
};

/**
 * @class MovingAverageMinMaxObserver
 * @brief 이동 평균을 사용하는 min-max observer
 */
class MovingAverageMinMaxObserver : public ObserverBase {
public:
    MovingAverageMinMaxObserver(
        int nbits = 8,
        QScheme qscheme = QScheme::PER_TENSOR_SYMMETRIC,
        double averaging_constant = 0.01,
        torch::Dtype dtype = torch::kFloat32
    );

    torch::Tensor forward(torch::Tensor x) override;
    void calculate_qparams() override;
    void reset() override;

private:
    torch::Tensor min_val_;
    torch::Tensor max_val_;
    double averaging_constant_;  ///< 이동 평균 상수
    int64_t num_batches_tracked_;  ///< 처리된 배치 수
};

/**
 * @class PerChannelMinMaxObserver
 * @brief Per-channel min-max observer
 */
class PerChannelMinMaxObserver : public ObserverBase {
public:
    PerChannelMinMaxObserver(
        int nbits = 8,
        int64_t channel_axis = 0,
        QScheme qscheme = QScheme::PER_CHANNEL_SYMMETRIC,
        torch::Dtype dtype = torch::kFloat32
    );

    torch::Tensor forward(torch::Tensor x) override;
    void calculate_qparams() override;
    void reset() override;

    /**
     * @brief DDP 환경에서 통계 동기화
     */
    void sync_statistics();

private:
    torch::Tensor min_val_;
    torch::Tensor max_val_;
    int64_t channel_axis_;  ///< 채널 차원 인덱스
};

/**
 * @brief Observer 팩토리 함수
 */
std::shared_ptr<ObserverBase> create_observer(
    const std::string& observer_type,
    int nbits,
    QScheme qscheme,
    int64_t channel_axis = 0
);

}  // namespace quantization
}  // namespace qat

