/**
 * @file packing.h
 * @brief INT4/INT8 양자화 값 패킹 및 언패킹 유틸리티
 * 
 * INT4: 2개의 값을 1byte에 저장 (LSB first)
 * INT8: 패킹 불필요 (1 value = 1 byte)
 */

#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <vector>

namespace qat {
namespace quantization {

/**
 * @brief INT4 가중치 패킹
 * 
 * 2개의 INT4 값(각 4bit)을 1byte로 패킹
 * TensorRT 규격: [w0 & 0x0F] | [w1 << 4]
 * 
 * @param weights INT8 텐서 (값 범위: -8~7)
 * @return 패킹된 UINT8 텐서 (크기: weights.numel() / 2)
 */
torch::Tensor pack_int4_weights(torch::Tensor weights);

/**
 * @brief INT4 가중치 언패킹
 * 
 * @param packed 패킹된 UINT8 텐서
 * @return 언패킹된 INT8 텐서
 */
torch::Tensor unpack_int4_weights(torch::Tensor packed);

/**
 * @brief INT4 가중치를 FP32로 역양자화
 * 
 * @param packed 패킹된 INT4 가중치
 * @param scale Scale 텐서 (per-channel or per-tensor)
 * @param zero_point Zero-point 텐서
 * @param original_shape 원본 shape
 * @param channel_axis Per-channel 모드의 채널 축 (per-tensor이면 -1)
 * @return FP32 텐서
 */
torch::Tensor dequantize_int4_weights(
    torch::Tensor packed,
    torch::Tensor scale,
    torch::Tensor zero_point,
    torch::IntArrayRef original_shape,
    int64_t channel_axis = -1
);

/**
 * @brief INT8 가중치를 FP32로 역양자화
 * 
 * @param quantized INT8 텐서
 * @param scale Scale 텐서
 * @param zero_point Zero-point 텐서
 * @param channel_axis Per-channel 모드의 채널 축 (-1이면 per-tensor)
 * @return FP32 텐서
 */
torch::Tensor dequantize_int8_weights(
    torch::Tensor quantized,
    torch::Tensor scale,
    torch::Tensor zero_point,
    int64_t channel_axis = -1
);

/**
 * @brief 패킹 정확도 테스트
 * 
 * pack → unpack이 원본과 동일한지 검증
 * 
 * @param weights 테스트할 INT8 텐서
 * @return 정확도 (1.0 = 완벽)
 */
double test_packing_accuracy(torch::Tensor weights);

/**
 * @class PackedInt4Tensor
 * @brief INT4 패킹 텐서 래퍼 클래스
 * 
 * 추론 시 사용할 INT4 가중치 저장 클래스
 */
class PackedInt4Tensor {
public:
    PackedInt4Tensor(
        torch::Tensor packed_data,
        torch::Tensor scale,
        torch::Tensor zero_point,
        torch::IntArrayRef original_shape,
        int64_t channel_axis = -1
    );

    /**
     * @brief FP32로 역양자화하여 반환
     */
    torch::Tensor dequantize() const;

    /**
     * @brief 메모리 크기 (bytes)
     */
    size_t memory_size() const;

    /**
     * @brief 압축률 계산
     * @return FP32 대비 메모리 비율 (예: 0.125 = 8배 압축)
     */
    float compression_ratio() const;

    // Getters
    torch::Tensor get_packed_data() const { return packed_data_; }
    torch::Tensor get_scale() const { return scale_; }
    torch::Tensor get_zero_point() const { return zero_point_; }
    torch::IntArrayRef get_original_shape() const { return original_shape_; }

private:
    torch::Tensor packed_data_;      ///< 패킹된 UINT8 데이터
    torch::Tensor scale_;            ///< Scale 텐서
    torch::Tensor zero_point_;       ///< Zero-point 텐서
    std::vector<int64_t> original_shape_;  ///< 원본 shape
    int64_t channel_axis_;           ///< 채널 축 (-1 = per-tensor)
};

}  // namespace quantization
}  // namespace qat

