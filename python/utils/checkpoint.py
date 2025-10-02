"""체크포인트 관리 유틸리티"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional
import torch
import shutil

logger = logging.getLogger(__name__)


class CheckpointManager:
    """체크포인트 저장/로드 관리"""
    
    def __init__(self, output_dir: str, max_checkpoints: int = 3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.checkpoints = []
    
    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        metrics: Dict[str, float],
        is_best: bool = False,
    ):
        """체크포인트 저장
        
        Args:
            epoch: 현재 에폭
            model: 모델
            optimizer: 옵티마이저
            scheduler: 스케줄러
            metrics: 평가 메트릭
            is_best: 최고 성능 모델 여부
        """
        checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch}.pt"
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # 체크포인트 리스트 업데이트
        self.checkpoints.append((epoch, checkpoint_path, metrics))
        self._cleanup_old_checkpoints()
        
        # Best 모델 저장
        if is_best:
            best_path = self.output_dir / "best_model.pt"
            shutil.copy2(checkpoint_path, best_path)
            logger.info(f"Best model saved: {best_path}")
    
    def load(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """체크포인트 로드
        
        Args:
            checkpoint_path: 체크포인트 파일 경로
            model: 모델
            optimizer: 옵티마이저 (선택)
            scheduler: 스케줄러 (선택)
        
        Returns:
            체크포인트 정보 딕셔너리
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        model.load_state_dict(checkpoint["model_state_dict"])
        
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if scheduler and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        logger.info(f"Checkpoint loaded: {checkpoint_path}")
        logger.info(f"Resumed from epoch {checkpoint['epoch']}")
        
        return checkpoint
    
    def _cleanup_old_checkpoints(self):
        """오래된 체크포인트 삭제"""
        if len(self.checkpoints) <= self.max_checkpoints:
            return
        
        # Perplexity 기준으로 정렬 (낮을수록 좋음)
        self.checkpoints.sort(key=lambda x: x[2].get("eval/perplexity", float("inf")))
        
        # 최악의 체크포인트 삭제
        while len(self.checkpoints) > self.max_checkpoints:
            _, path, _ = self.checkpoints.pop()
            if path.exists():
                path.unlink()
                logger.info(f"Old checkpoint removed: {path}")

