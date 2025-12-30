"""
Utility functions cho toàn bộ project
"""

import yaml
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """
    Load configuration từ file YAML hoặc JSON
    
    Args:
        config_path: Đường dẫn file config
        
    Returns:
        Dictionary chứa config
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"File config không tồn tại: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Định dạng config không hỗ trợ: {config_path.suffix}")
    
    return config


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    filepath: str
):
    """
    Lưu checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Epoch hiện tại
        metrics: Dictionary chứa các metrics
        filepath: Đường dẫn lưu checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(checkpoint, filepath)
    logger.info(f"Đã lưu checkpoint: {filepath}")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: str = 'cpu'
) -> Dict:
    """
    Load checkpoint
    
    Args:
        filepath: Đường dẫn checkpoint
        model: PyTorch model
        optimizer: Optimizer (optional)
        device: Device để load
        
    Returns:
        Dictionary chứa thông tin checkpoint
    """
    checkpoint = torch.load(filepath, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logger.info(f"Đã load checkpoint từ: {filepath}")
    logger.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    logger.info(f"Metrics: {checkpoint.get('metrics', {})}")
    
    return checkpoint


def set_seed(seed: int = 42):
    """
    Set random seed cho reproducibility
    
    Args:
        seed: Random seed
    """
    import random
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    logger.info(f"Set random seed: {seed}")


class AverageMeter:
    """
    Tính trung bình của một metric
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_iou(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """
    Tính Intersection over Union
    
    Args:
        pred: Prediction (H, W) hoặc (B, H, W)
        target: Ground truth (H, W) hoặc (B, H, W)
        threshold: Threshold cho binary prediction
        
    Returns:
        IoU score
    """
    pred_binary = (pred > threshold).astype(np.uint8)
    target_binary = (target > threshold).astype(np.uint8)
    
    intersection = (pred_binary & target_binary).sum()
    union = (pred_binary | target_binary).sum()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    iou = intersection / union
    return float(iou)


def compute_dice(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """
    Tính Dice coefficient
    
    Args:
        pred: Prediction (H, W) hoặc (B, H, W)
        target: Ground truth (H, W) hoặc (B, H, W)
        threshold: Threshold cho binary prediction
        
    Returns:
        Dice score
    """
    pred_binary = (pred > threshold).astype(np.uint8)
    target_binary = (target > threshold).astype(np.uint8)
    
    intersection = (pred_binary & target_binary).sum()
    total = pred_binary.sum() + target_binary.sum()
    
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    
    dice = (2.0 * intersection) / total
    return float(dice)


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test seed
    set_seed(42)
    print("✓ Seed set")
    
    # Test AverageMeter
    meter = AverageMeter()
    meter.update(0.5)
    meter.update(0.7)
    meter.update(0.9)
    print(f"✓ AverageMeter: avg = {meter.avg:.3f}")
    
    # Test metrics
    pred = np.random.rand(256, 256)
    target = np.random.randint(0, 2, (256, 256))
    iou = compute_iou(pred, target)
    dice = compute_dice(pred, target)
    print(f"✓ IoU: {iou:.3f}")
    print(f"✓ Dice: {dice:.3f}")
    
    print("\nAll tests passed!")
