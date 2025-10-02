"""평가 메트릭 유틸리티"""

import math
from typing import Dict, List, Optional
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import wandb


def calculate_perplexity(loss: float) -> float:
    """Loss로부터 Perplexity 계산
    
    Perplexity = exp(loss)
    """
    try:
        perplexity = math.exp(loss)
        # 수치 안정성: 너무 큰 값 방지
        if perplexity > 1e10:
            return float('inf')
        return perplexity
    except OverflowError:
        return float('inf')


class MetricsTracker:
    """학습 메트릭 추적 및 로깅"""
    
    def __init__(
        self,
        log_dir: str,
        use_wandb: bool = False,
        wandb_config: Optional[Dict] = None,
    ):
        self.log_dir = log_dir
        self.use_wandb = use_wandb
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir)
        
        # W&B 초기화
        if use_wandb and wandb_config:
            wandb.init(
                project=wandb_config.get("wandb_project", "cpp_qat"),
                name=wandb_config.get("wandb_run_name"),
                entity=wandb_config.get("wandb_entity"),
                config=wandb_config,
            )
        
        self.step = 0
        self.history = []
    
    def log_step(self, metrics: Dict[str, float]):
        """Step별 메트릭 로깅"""
        self.step += 1
        
        # TensorBoard
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, self.step)
        
        # W&B
        if self.use_wandb:
            wandb.log(metrics, step=self.step)
    
    def log_epoch(self, metrics: Dict[str, float]):
        """Epoch별 메트릭 로깅"""
        self.history.append(metrics)
        
        # TensorBoard
        epoch = metrics.get("epoch", len(self.history))
        for key, value in metrics.items():
            if key != "epoch":
                self.writer.add_scalar(f"epoch/{key}", value, epoch)
        
        # W&B
        if self.use_wandb:
            wandb.log({f"epoch/{k}": v for k, v in metrics.items()})
    
    def log_model_graph(self, model, input_sample):
        """모델 그래프 로깅"""
        try:
            self.writer.add_graph(model, input_sample)
        except Exception as e:
            print(f"Failed to log model graph: {e}")
    
    def close(self):
        """리소스 정리"""
        self.writer.close()
        if self.use_wandb:
            wandb.finish()


class QuantizationMetrics:
    """양자화 품질 평가 메트릭"""
    
    @staticmethod
    def calculate_snr(
        original: torch.Tensor,
        quantized: torch.Tensor,
    ) -> float:
        """Signal-to-Noise Ratio (dB) 계산"""
        signal_power = torch.mean(torch.square(original))
        noise_power = torch.mean(torch.square(original - quantized))
        
        if noise_power < 1e-10:
            return float('inf')
        
        snr = 10 * torch.log10(signal_power / noise_power)
        return snr.item()
    
    @staticmethod
    def calculate_quantization_error(
        original: torch.Tensor,
        quantized: torch.Tensor,
    ) -> Dict[str, float]:
        """양자화 오차 계산"""
        error = original - quantized
        
        return {
            "mse": torch.mean(torch.square(error)).item(),
            "mae": torch.mean(torch.abs(error)).item(),
            "max_error": torch.max(torch.abs(error)).item(),
            "snr_db": QuantizationMetrics.calculate_snr(original, quantized),
        }
    
    @staticmethod
    def analyze_scale_distribution(scales: torch.Tensor) -> Dict[str, float]:
        """Scale 분포 분석"""
        return {
            "min": scales.min().item(),
            "max": scales.max().item(),
            "mean": scales.mean().item(),
            "std": scales.std().item(),
            "median": scales.median().item(),
        }

