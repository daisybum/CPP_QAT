/**
 * @file monitor.h
 * @brief 양자화 품질 모니터링 유틸리티
 */

#pragma once

#include <torch/torch.h>
#include <string>
#include <map>
#include <vector>
#include <memory>

namespace qat {
namespace utils {

/**
 * @class QuantizationMonitor
 * @brief QAT 학습 중 양자화 품질 모니터링
 */
class QuantizationMonitor {
public:
    QuantizationMonitor(const std::string& log_dir = "./logs");

    /**
     * @brief 레이어별 양자화 통계 기록
     * @param layer_name 레이어 이름
     * @param original 원본 FP32 텐서
     * @param quantized Fake quantized 텐서
     */
    void log_layer_statistics(
        const std::string& layer_name,
        torch::Tensor original,
        torch::Tensor quantized
    );

    /**
     * @brief SNR (Signal-to-Noise Ratio) 계산
     * @param original 원본 신호
     * @param quantized 양자화된 신호
     * @return SNR (dB)
     */
    static double calculate_snr(
        torch::Tensor original,
        torch::Tensor quantized
    );

    /**
     * @brief Scale 분포 분석
     * @param layer_name 레이어 이름
     * @param scale Scale 텐서
     */
    void log_scale_distribution(
        const std::string& layer_name,
        torch::Tensor scale
    );

    /**
     * @brief 양자화 오차 메트릭 계산
     * @param original 원본 텐서
     * @param quantized 양자화된 텐서
     * @return {"mse", "mae", "max_error", "snr_db"}
     */
    static std::map<std::string, double> calculate_quantization_error(
        torch::Tensor original,
        torch::Tensor quantized
    );

    /**
     * @brief 전체 통계 요약
     */
    void print_summary() const;

    /**
     * @brief 통계를 CSV 파일로 저장
     */
    void save_to_csv(const std::string& filename) const;

private:
    std::string log_dir_;
    
    struct LayerStats {
        std::string name;
        double snr_db;
        double mse;
        double mae;
        double max_error;
    };
    
    std::vector<LayerStats> layer_statistics_;
};

/**
 * @class MemoryMonitor
 * @brief 메모리 사용량 모니터링
 */
class MemoryMonitor {
public:
    /**
     * @brief 현재 GPU 메모리 사용량 (bytes)
     */
    static size_t get_gpu_memory_usage();

    /**
     * @brief GPU 메모리 정보 출력
     */
    static void print_gpu_memory_info();

    /**
     * @brief 모델 메모리 크기 계산
     * @param model 모델
     * @return 메모리 크기 (bytes)
     */
    static size_t calculate_model_size(torch::nn::Module& model);

    /**
     * @brief 모델 파라미터 통계 출력
     */
    static void print_model_info(torch::nn::Module& model);
};

}  // namespace utils
}  // namespace qat

