"""
Dataset và DataLoader cho Model 1
Custom PyTorch Dataset với augmentation cho ảnh vệ tinh đa kênh
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import rasterio
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FlowerHotspotDataset(Dataset):
    """
    Dataset cho ảnh vệ tinh đa kênh và masks
    """
    
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int = 256,
        in_channels: int = 7,
        transform: Optional[A.Compose] = None,
        normalize: bool = True
    ):
        """
        Args:
            images_dir: Thư mục chứa ảnh đa kênh (.tif hoặc .npy)
            masks_dir: Thư mục chứa masks (.png hoặc .npy)
            image_size: Kích thước ảnh (H = W)
            in_channels: Số kênh ảnh (7 cho R,G,B,NIR,NDVI,EVI,SAVI)
            transform: Albumentations transform
            normalize: Có normalize không
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.in_channels = in_channels
        self.transform = transform
        self.normalize = normalize
        
        # Lấy danh sách files
        self.image_files = sorted(list(self.images_dir.glob('*.tif')) + 
                                  list(self.images_dir.glob('*.npy')))
        
        logger.info(f"Tìm thấy {len(self.image_files)} ảnh trong {images_dir}")
        
        if len(self.image_files) == 0:
            raise ValueError(f"Không tìm thấy ảnh nào trong {images_dir}")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def _load_image(self, image_path: Path) -> np.ndarray:
        """
        Load ảnh đa kênh
        
        Returns:
            Array shape (C, H, W)
        """
        if image_path.suffix == '.npy':
            # Load từ numpy array
            image = np.load(image_path)
        else:
            # Load từ GeoTIFF (rasterio)
            with rasterio.open(image_path) as src:
                image = src.read()  # Shape: (C, H, W)
        
        # Đảm bảo số kênh đúng
        if image.shape[0] != self.in_channels:
            logger.warning(f"Số kênh không khớp: {image.shape[0]} vs {self.in_channels}")
            # Lấy số kênh cần thiết
            image = image[:self.in_channels, :, :]
        
        return image
    
    def _load_mask(self, image_path: Path) -> np.ndarray:
        """
        Load mask tương ứng
        
        Returns:
            Array shape (H, W)
        """
        # Tạo tên file mask từ tên ảnh
        mask_name = image_path.stem + '.png'
        mask_path = self.masks_dir / mask_name
        
        # Fallback sang .npy nếu không tìm thấy .png
        if not mask_path.exists():
            mask_name = image_path.stem + '.npy'
            mask_path = self.masks_dir / mask_name
        
        if not mask_path.exists():
            logger.error(f"Không tìm thấy mask: {mask_path}")
            # Trả về mask rỗng
            return np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        if mask_path.suffix == '.npy':
            mask = np.load(mask_path)
        else:
            # Load từ PNG
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Normalize về 0-1
        if mask.max() > 1:
            mask = (mask > 127).astype(np.uint8)
        
        return mask
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize ảnh về khoảng [0, 1] hoặc [-1, 1]
        
        Args:
            image: Shape (C, H, W)
            
        Returns:
            Normalized image
        """
        # Normalize từng kênh
        normalized = np.zeros_like(image, dtype=np.float32)
        
        for c in range(image.shape[0]):
            channel = image[c, :, :].astype(np.float32)
            
            # Clip outliers (percentile-based)
            p2, p98 = np.percentile(channel, (2, 98))
            channel = np.clip(channel, p2, p98)
            
            # Min-max normalization
            c_min, c_max = channel.min(), channel.max()
            if c_max - c_min > 1e-6:
                channel = (channel - c_min) / (c_max - c_min)
            else:
                channel = np.zeros_like(channel)
            
            normalized[c, :, :] = channel
        
        return normalized
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Lấy một sample
        
        Returns:
            (image, mask) tensors
        """
        # Load image và mask
        image_path = self.image_files[idx]
        image = self._load_image(image_path)  # (C, H, W)
        mask = self._load_mask(image_path)    # (H, W)
        
        # Convert to (H, W, C) cho albumentations
        image = np.transpose(image, (1, 2, 0))  # (H, W, C)
        
        # Normalize
        if self.normalize:
            # Đưa về (C, H, W) để normalize
            image = np.transpose(image, (2, 0, 1))
            image = self._normalize_image(image)
            image = np.transpose(image, (1, 2, 0))  # Lại về (H, W, C)
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        else:
            # Convert to tensor manually
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
            mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        return image, mask


def get_training_augmentation(image_size: int = 256) -> A.Compose:
    """
    Tạo augmentation pipeline cho training
    
    Args:
        image_size: Kích thước ảnh
        
    Returns:
        Albumentations Compose
    """
    return A.Compose([
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.1,
            rotate_limit=45,
            p=0.5
        ),
        
        # Resize (nếu cần)
        A.Resize(image_size, image_size),
        
        # Intensity transforms (nhẹ cho ảnh vệ tinh)
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.3
        ),
        
        # To tensor
        ToTensorV2()
    ])


def get_validation_augmentation(image_size: int = 256) -> A.Compose:
    """
    Tạo transform cho validation (không augment)
    
    Args:
        image_size: Kích thước ảnh
        
    Returns:
        Albumentations Compose
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        ToTensorV2()
    ])


def create_dataloaders(
    config: Dict,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Tạo train và validation dataloaders từ config
    
    Args:
        config: Configuration dictionary
        num_workers: Số worker cho DataLoader
        
    Returns:
        (train_loader, val_loader)
    """
    data_config = config['data']
    training_config = config['training']
    aug_config = config.get('augmentation', {})
    
    image_size = data_config['image_size']
    batch_size = training_config['batch_size']
    
    # Tạo transforms
    if aug_config.get('enable', True):
        train_transform = get_training_augmentation(image_size)
    else:
        train_transform = get_validation_augmentation(image_size)
    
    val_transform = get_validation_augmentation(image_size)
    
    # Tạo datasets
    train_dataset = FlowerHotspotDataset(
        images_dir=data_config['train_images_dir'],
        masks_dir=data_config['train_masks_dir'],
        image_size=image_size,
        in_channels=data_config['in_channels'],
        transform=train_transform,
        normalize=True
    )
    
    val_dataset = FlowerHotspotDataset(
        images_dir=data_config['val_images_dir'],
        masks_dir=data_config['val_masks_dir'],
        image_size=image_size,
        in_channels=data_config['in_channels'],
        transform=val_transform,
        normalize=True
    )
    
    # Tạo dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset: {len(val_dataset)} samples")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    print("Testing FlowerHotspotDataset...")
    
    # Tạo dummy data để test
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir = os.path.join(tmpdir, 'images')
        masks_dir = os.path.join(tmpdir, 'masks')
        os.makedirs(images_dir)
        os.makedirs(masks_dir)
        
        # Tạo dummy image và mask
        dummy_image = np.random.randn(7, 256, 256).astype(np.float32)
        dummy_mask = np.random.randint(0, 2, (256, 256)).astype(np.uint8)
        
        np.save(os.path.join(images_dir, 'test_001.npy'), dummy_image)
        np.save(os.path.join(masks_dir, 'test_001.npy'), dummy_mask)
        
        # Test dataset
        dataset = FlowerHotspotDataset(
            images_dir=images_dir,
            masks_dir=masks_dir,
            image_size=256,
            in_channels=7,
            transform=get_training_augmentation(256),
            normalize=True
        )
        
        # Get một sample
        image, mask = dataset[0]
        
        print(f"Image shape: {image.shape}")
        print(f"Image dtype: {image.dtype}")
        print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
        print(f"Mask shape: {mask.shape}")
        print(f"Mask dtype: {mask.dtype}")
        print(f"Unique mask values: {torch.unique(mask)}")
        
        print("\nDataset test passed!")
