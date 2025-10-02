/**
 * @file test_observer.cpp
 * @brief Observer 단위 테스트
 */

#include <gtest/gtest.h>
#include "quantization/observer.h"

using namespace qat::quantization;

// Per-Tensor Observer 테스트
TEST(ObserverTest, MinMaxObserverBasic) {
    auto observer = MinMaxObserver(8, QScheme::PER_TENSOR_SYMMETRIC);
    
    // 데이터 입력
    auto x = torch::randn({10, 20});
    observer.forward(x);
    
    // Qparams 계산
    observer.calculate_qparams();
    
    auto scale = observer.get_scale();
    auto zero_point = observer.get_zero_point();
    
    // 검증
    EXPECT_TRUE(scale.defined());
    EXPECT_TRUE(zero_point.defined());
    EXPECT_GT(scale.item<float>(), 0.0f);
    
    // Symmetric이므로 zero_point = 0
    EXPECT_EQ(zero_point.item<int32_t>(), 0);
}

// Per-Channel Observer 테스트
TEST(ObserverTest, PerChannelObserver) {
    int64_t num_channels = 4;
    auto observer = PerChannelMinMaxObserver(
        4,  // INT4
        0,  // channel_axis
        QScheme::PER_CHANNEL_SYMMETRIC
    );
    
    // 데이터: [4 channels, 8 features]
    auto x = torch::randn({num_channels, 8});
    observer.forward(x);
    observer.calculate_qparams();
    
    auto scale = observer.get_scale();
    auto zero_point = observer.get_zero_point();
    
    // 채널별 scale 확인
    EXPECT_EQ(scale.size(0), num_channels);
    EXPECT_EQ(zero_point.size(0), num_channels);
    
    // 모든 scale > 0
    EXPECT_TRUE(torch::all(scale > 0).item<bool>());
}

// 이동 평균 Observer 테스트
TEST(ObserverTest, MovingAverageObserver) {
    auto observer = MovingAverageMinMaxObserver(
        8,
        QScheme::PER_TENSOR_SYMMETRIC,
        0.1  // averaging_constant
    );
    
    // 여러 배치 입력
    for (int i = 0; i < 10; ++i) {
        auto x = torch::randn({5, 10});
        observer.forward(x);
    }
    
    observer.calculate_qparams();
    
    auto scale = observer.get_scale();
    EXPECT_TRUE(scale.defined());
    EXPECT_GT(scale.item<float>(), 0.0f);
}

// INT4 범위 테스트
TEST(ObserverTest, INT4Range) {
    auto observer = MinMaxObserver(4, QScheme::PER_TENSOR_SYMMETRIC);
    
    // 알려진 범위의 데이터
    auto x = torch::arange(-10.0f, 10.0f, 0.1f);
    observer.forward(x);
    observer.calculate_qparams();
    
    auto scale = observer.get_scale();
    
    // INT4 symmetric: -8 ~ 7
    // scale = max(abs(-10), abs(10)) / 7 = 10 / 7 ≈ 1.43
    EXPECT_NEAR(scale.item<float>(), 10.0f / 7.0f, 0.01f);
}

// Reset 기능 테스트
TEST(ObserverTest, Reset) {
    auto observer = MinMaxObserver(8, QScheme::PER_TENSOR_SYMMETRIC);
    
    // 첫 번째 관측
    auto x1 = torch::randn({10, 10});
    observer.forward(x1);
    observer.calculate_qparams();
    auto scale1 = observer.get_scale().clone();
    
    // Reset
    observer.reset();
    
    // 두 번째 관측
    auto x2 = torch::randn({10, 10}) * 2.0;  // 더 큰 범위
    observer.forward(x2);
    observer.calculate_qparams();
    auto scale2 = observer.get_scale();
    
    // Scale이 달라져야 함
    EXPECT_NE(scale1.item<float>(), scale2.item<float>());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

