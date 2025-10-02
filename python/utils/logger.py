"""로깅 유틸리티"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = None,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """로거 설정
    
    Args:
        name: 로거 이름 (None이면 root logger)
        log_file: 로그 파일 경로
        level: 로그 레벨
    
    Returns:
        설정된 logger 인스턴스
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 기존 핸들러 제거
    logger.handlers.clear()
    
    # 포맷 설정
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 파일 핸들러
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

