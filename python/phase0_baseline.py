#!/usr/bin/env python3
"""
Phase 0: FP32 Baseline Training
Cerebras-GPT-1.3B 파인튜닝 (양자화 없음)

이 스크립트는 QAT를 위한 baseline 성능을 확립합니다.
목표 Perplexity: < 15.0
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler,
    set_seed,
)
from datasets import load_dataset
import wandb
from tqdm import tqdm
import yaml

# 프로젝트 루트를 Python path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from python.utils.metrics import calculate_perplexity, MetricsTracker
from python.utils.logger import setup_logger
from python.utils.checkpoint import CheckpointManager
from python.data.dataset import create_dataloaders

logger = logging.getLogger(__name__)


class BaselineTrainer:
    """FP32 Baseline 학습 클래스"""
    
    def __init__(self, config: dict, local_rank: int = -1):
        self.config = config
        self.local_rank = local_rank
        self.is_distributed = local_rank != -1
        self.is_main_process = local_rank in [-1, 0]
        
        # Device 설정
        if self.is_distributed:
            self.device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Device: {self.device}, Distributed: {self.is_distributed}")
        
        # Seed 설정
        set_seed(config["training"]["seed"])
        
        # 초기화
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataloader = None
        self.eval_dataloader = None
        self.checkpoint_manager = None
        self.metrics_tracker = None
        
    def setup(self):
        """모델, 옵티마이저, 데이터 로더 초기화"""
        logger.info("Setting up model and data...")
        
        # 1. 모델 로드
        model_name = self.config["model"]["name"]
        logger.info(f"Loading model: {model_name}")
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        self.model.to(self.device)
        
        # Gradient checkpointing (메모리 절약)
        if self.config["hardware"].get("gradient_checkpointing", False):
            self.model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled")
        
        # DDP 래핑
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=self.config["distributed"]["find_unused_parameters"],
            )
            logger.info("Model wrapped with DDP")
        
        # 2. 데이터 로더
        tokenizer = AutoTokenizer.from_pretrained(
            self.config["data"]["tokenizer_name"],
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        self.train_dataloader, self.eval_dataloader = create_dataloaders(
            self.config,
            tokenizer,
            is_distributed=self.is_distributed,
            world_size=dist.get_world_size() if self.is_distributed else 1,
            rank=self.local_rank if self.is_distributed else 0,
        )
        
        logger.info(f"Train batches: {len(self.train_dataloader)}, "
                   f"Eval batches: {len(self.eval_dataloader)}")
        
        # 3. Optimizer
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": self.config["training"]["weight_decay"],
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.config["training"]["learning_rate"],
            betas=(self.config["training"]["adam_beta1"], 
                   self.config["training"]["adam_beta2"]),
            eps=self.config["training"]["adam_epsilon"],
        )
        
        # 4. 스케줄러
        num_epochs = self.config["training"]["num_train_epochs"]
        grad_accum_steps = self.config["training"]["gradient_accumulation_steps"]
        num_training_steps = len(self.train_dataloader) * num_epochs // grad_accum_steps
        num_warmup_steps = int(num_training_steps * self.config["training"]["warmup_ratio"])
        
        self.scheduler = get_scheduler(
            self.config["training"]["lr_scheduler_type"],
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        
        logger.info(f"Total training steps: {num_training_steps}, "
                   f"Warmup steps: {num_warmup_steps}")
        
        # 5. 체크포인트 매니저
        if self.is_main_process:
            self.checkpoint_manager = CheckpointManager(
                self.config["training"]["output_dir"],
                max_checkpoints=self.config["training"]["save_total_limit"],
            )
            
            self.metrics_tracker = MetricsTracker(
                log_dir=self.config["training"]["logging_dir"],
                use_wandb=self.is_main_process,
                wandb_config=self.config["monitoring"],
            )
    
    def train_epoch(self, epoch: int) -> float:
        """한 에폭 학습"""
        self.model.train()
        total_loss = 0.0
        grad_accum_steps = self.config["training"]["gradient_accumulation_steps"]
        
        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {epoch}",
            disable=not self.is_main_process,
        )
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(progress_bar):
            # Device로 이동
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward
            outputs = self.model(**batch)
            loss = outputs.loss / grad_accum_steps
            
            # Backward
            loss.backward()
            
            # Gradient accumulation
            if (step + 1) % grad_accum_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["training"]["max_grad_norm"],
                )
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # 로깅
                if self.is_main_process and self.metrics_tracker:
                    self.metrics_tracker.log_step({
                        "train/loss": loss.item() * grad_accum_steps,
                        "train/learning_rate": self.scheduler.get_last_lr()[0],
                        "train/epoch": epoch,
                    })
            
            total_loss += loss.item() * grad_accum_steps
            progress_bar.set_postfix({"loss": f"{loss.item() * grad_accum_steps:.4f}"})
        
        avg_loss = total_loss / len(self.train_dataloader)
        return avg_loss
    
    @torch.no_grad()
    def evaluate(self) -> dict:
        """모델 평가"""
        self.model.eval()
        total_loss = 0.0
        
        progress_bar = tqdm(
            self.eval_dataloader,
            desc="Evaluating",
            disable=not self.is_main_process,
        )
        
        for batch in progress_bar:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            total_loss += outputs.loss.item()
        
        avg_loss = total_loss / len(self.eval_dataloader)
        perplexity = calculate_perplexity(avg_loss)
        
        metrics = {
            "eval/loss": avg_loss,
            "eval/perplexity": perplexity,
        }
        
        return metrics
    
    def train(self):
        """전체 학습 루프"""
        logger.info("Starting training...")
        
        num_epochs = self.config["training"]["num_train_epochs"]
        best_perplexity = float("inf")
        target_perplexity = self.config["evaluation"]["target_perplexity"]
        
        for epoch in range(1, num_epochs + 1):
            # 학습
            train_loss = self.train_epoch(epoch)
            logger.info(f"Epoch {epoch}: Train Loss = {train_loss:.4f}")
            
            # 평가
            if epoch % self.config["training"].get("eval_epochs", 1) == 0:
                eval_metrics = self.evaluate()
                perplexity = eval_metrics["eval/perplexity"]
                
                logger.info(f"Epoch {epoch}: Perplexity = {perplexity:.2f}")
                
                # 메트릭 로깅
                if self.is_main_process and self.metrics_tracker:
                    self.metrics_tracker.log_epoch({
                        **eval_metrics,
                        "train/loss": train_loss,
                        "epoch": epoch,
                    })
                
                # 체크포인트 저장
                if self.is_main_process:
                    is_best = perplexity < best_perplexity
                    best_perplexity = min(best_perplexity, perplexity)
                    
                    self.checkpoint_manager.save(
                        epoch=epoch,
                        model=self.model.module if self.is_distributed else self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        metrics=eval_metrics,
                        is_best=is_best,
                    )
                    
                    # 목표 달성 확인
                    if perplexity <= target_perplexity:
                        logger.info(f"✅ Target perplexity {target_perplexity} achieved!")
        
        logger.info("Training completed!")
        logger.info(f"Best Perplexity: {best_perplexity:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Phase 0: FP32 Baseline Training")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for DDP")
    args = parser.parse_args()
    
    # Config 로드
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 로거 설정
    setup_logger(
        log_file=Path(config["training"]["logging_dir"]) / "train.log",
        level=logging.INFO,
    )
    
    # DDP 초기화
    if args.local_rank != -1:
        dist.init_process_group(backend=config["distributed"]["backend"])
        logger.info(f"DDP initialized: rank {args.local_rank}")
    
    # 학습 시작
    trainer = BaselineTrainer(config, local_rank=args.local_rank)
    trainer.setup()
    trainer.train()
    
    # DDP 정리
    if args.local_rank != -1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

