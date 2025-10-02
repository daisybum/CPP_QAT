/**
 * @file test_packing.cpp
 * @brief INT4 패킹/언패킹 단위 테스트
 */

#include <gtest/gtest.h>
#include "quantization/packing.h"

using namespace qat::quantization;

// 기본 패킹/언패킹 테스트
TEST(PackingTest, INT4PackUnpackRoundTrip) {
    // INT4 범위: -8 ~ 7
    auto weights = torch::randint(-8, 8, {128}, torch::kInt8);
    
    // Pack
    auto packed = pack_int4_weights(weights);
    
    // 크기 확인: 128 / 2 = 64 bytes
    EXPECT_EQ(packed.numel(), 64);
    EXPECT_EQ(packed.dtype(), torch::kUInt8);
    
    // Unpack
    auto unpacked = unpack_int4_weights(packed);
    
    // 원본과 일치하는지 확인
    EXPECT_TRUE(torch::allclose(weights.to(torch::kFloat32), 
                                unpacked.to(torch::kFloat32)));
}

// 특정 패턴 테스트
TEST(PackingTest, KnownPattern) {
    // 알려진 패턴: [0, 1, 2, 3, -8, -7, -6, -5]
    auto weights = torch::tensor({0, 1, 2, 3, -8, -7, -6, -5}, torch::kInt8);
    
    auto packed = pack_int4_weights(weights);
    auto unpacked = unpack_int4_weights(packed);
    
    // 검증
    for (int i = 0; i < weights.size(0); ++i) {
        EXPECT_EQ(weights[i].item<int8_t>(), unpacked[i].item<int8_t>())
            << "Mismatch at index " << i;
    }
}

// 역양자화 테스트
TEST(PackingTest, DequantizeINT4) {
    // 원본 FP32 가중치
    auto original = torch::randn({64});
    
    // 양자화 파라미터
    auto scale = torch::tensor({0.1f});
    auto zero_point = torch::zeros({1}, torch::kInt32);
    
    // 양자화
    auto quantized = torch::round(original / scale).clamp(-8, 7).to(torch::kInt8);
    
    // 패킹
    auto packed = pack_int4_weights(quantized);
    
    // 역양자화
    auto dequantized = dequantize_int4_weights(
        packed,
        scale,
        zero_point,
        original.sizes(),
        -1  // per-tensor
    );
    
    // 원본과 유사한지 확인 (양자화 오차 존재)
    auto mse = torch::mse_loss(original, dequantized);
    EXPECT_LT(mse.item<float>(), 0.1f);  // MSE < 0.1
}

// Per-channel 역양자화 테스트
TEST(PackingTest, PerChannelDequantize) {
    int64_t num_channels = 4;
    int64_t features = 32;
    
    // 원본 가중치 [4, 32]
    auto original = torch::randn({num_channels, features});
    
    // Per-channel scale
    auto scale = torch::abs(torch::randn({num_channels})) + 0.01f;
    auto zero_point = torch::zeros({num_channels}, torch::kInt32);
    
    // Per-channel 양자화
    auto quantized = torch::zeros_like(original, torch::kInt8);
    for (int64_t c = 0; c < num_channels; ++c) {
        quantized[c] = torch::round(original[c] / scale[c].item<float>())
                           .clamp(-8, 7).to(torch::kInt8);
    }
    
    // 평탄화 및 패킹
    auto flat_quantized = quantized.flatten();
    auto packed = pack_int4_weights(flat_quantized);
    
    // 역양자화
    auto dequantized = dequantize_int4_weights(
        packed,
        scale,
        zero_point,
        original.sizes(),
        0  // channel_axis = 0
    );
    
    // 검증
    EXPECT_EQ(dequantized.sizes(), original.sizes());
    
    // 채널별 오차 확인
    for (int64_t c = 0; c < num_channels; ++c) {
        auto channel_mse = torch::mse_loss(original[c], dequantized[c]);
        EXPECT_LT(channel_mse.item<float>(), 0.5f);
    }
}

// 패킹 정확도 테스트
TEST(PackingTest, PackingAccuracy) {
    auto weights = torch::randint(-8, 8, {1000}, torch::kInt8);
    
    double accuracy = test_packing_accuracy(weights);
    
    // 100% 정확도 기대
    EXPECT_EQ(accuracy, 1.0);
}

// PackedInt4Tensor 클래스 테스트
TEST(PackingTest, PackedInt4TensorClass) {
    auto original = torch::randn({16, 32});
    auto scale = torch::tensor({0.1f});
    auto zero_point = torch::zeros({1}, torch::kInt32);
    
    // 양자화 및 패킹
    auto quantized = torch::round(original / scale.item<float>())
                         .clamp(-8, 7).to(torch::kInt8);
    auto packed_data = pack_int4_weights(quantized.flatten());
    
    // PackedInt4Tensor 생성
    PackedInt4Tensor packed_tensor(
        packed_data,
        scale,
        zero_point,
        original.sizes(),
        -1  // per-tensor
    );
    
    // 역양자화
    auto dequantized = packed_tensor.dequantize();
    
    // Shape 확인
    EXPECT_EQ(dequantized.sizes(), original.sizes());
    
    // 압축률 확인: FP32(4 bytes) → INT4(0.5 bytes) = 8배
    float compression = packed_tensor.compression_ratio();
    EXPECT_NEAR(compression, 0.125f, 0.01f);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

