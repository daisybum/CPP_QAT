"""데이터셋 로더"""

import logging
from typing import Dict, Tuple
import torch
from torch.utils.data import DataLoader, DistributedSampler
from datasets import load_dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def preprocess_function(
    examples: Dict,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
):
    """데이터 전처리 함수"""
    # 텍스트 토크나이징
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
        return_tensors=None,
    )
    
    # Causal LM을 위한 labels 설정 (input_ids와 동일)
    tokenized["labels"] = tokenized["input_ids"].copy()
    
    return tokenized


def create_dataloaders(
    config: Dict,
    tokenizer: PreTrainedTokenizer,
    is_distributed: bool = False,
    world_size: int = 1,
    rank: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """학습 및 평가 데이터 로더 생성
    
    Args:
        config: 설정 딕셔너리
        tokenizer: 토크나이저
        is_distributed: 분산 학습 여부
        world_size: 전체 프로세스 수
        rank: 현재 프로세스 rank
    
    Returns:
        (train_dataloader, eval_dataloader) 튜플
    """
    data_config = config["data"]
    training_config = config["training"]
    
    # 데이터셋 로드
    logger.info(f"Loading dataset: {data_config['dataset_name']}")
    
    if data_config["dataset_name"] == "wikitext":
        dataset = load_dataset(
            data_config["dataset_name"],
            data_config["dataset_config"],
        )
    else:
        # 커스텀 데이터셋
        dataset = load_dataset(
            data_config["dataset_name"],
            split=data_config.get("train_split", "train"),
        )
    
    # 빈 텍스트 필터링
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 0)
    
    # 전처리
    logger.info("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(
            examples,
            tokenizer,
            data_config["max_seq_length"],
        ),
        batched=True,
        num_proc=data_config.get("preprocessing_num_workers", 4),
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )
    
    # Train/Eval split
    train_dataset = tokenized_dataset[data_config.get("train_split", "train")]
    eval_dataset = tokenized_dataset[data_config.get("validation_split", "validation")]
    
    # 샘플 수 제한 (디버깅용)
    if data_config.get("max_train_samples"):
        train_dataset = train_dataset.select(range(data_config["max_train_samples"]))
    if data_config.get("max_eval_samples"):
        eval_dataset = eval_dataset.select(range(data_config["max_eval_samples"]))
    
    logger.info(f"Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}")
    
    # Sampler 설정
    train_sampler = None
    eval_sampler = None
    
    if is_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        eval_sampler = DistributedSampler(
            eval_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
    
    # DataLoader 생성
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=training_config["per_device_train_batch_size"],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=data_config.get("num_workers", 4),
        pin_memory=training_config.get("dataloader_pin_memory", True),
        drop_last=True,
    )
    
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=training_config["per_device_eval_batch_size"],
        sampler=eval_sampler,
        shuffle=False,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=training_config.get("dataloader_pin_memory", True),
        drop_last=False,
    )
    
    return train_dataloader, eval_dataloader

