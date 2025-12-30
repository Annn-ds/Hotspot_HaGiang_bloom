"""
Train Model 1 (U-Net Segmentation)
Training script cho flower hotspot detection
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import argparse
from tqdm import tqdm
import yaml
from datetime import datetime

from src.models.model1_unet import UNetFlowerDetector, CombinedLoss
from src.data.dataset import FlowerHotspotDataset, get_training_augmentation, get_validation_augmentation

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ManifestDataset(torch.utils.data.Dataset):
    """
    Dataset from manifest CSV (image_path, mask_path)
    """
    def __init__(self, image_paths, mask_paths, transform=None, normalize=True):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.normalize = normalize
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        import rasterio
        import cv2
        
        # Load image
        with rasterio.open(self.image_paths[idx]) as src:
            image = src.read()  # (C, H, W)
        
        # Load mask
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        
        # Transpose image to (H, W, C) for albumentations
        image = np.transpose(image, (1, 2, 0))  # (H, W, C)
        
        # Normalize
        if self.normalize:
            image = image.astype(np.float32)
            for c in range(image.shape[2]):
                channel = image[:, :, c]
                p2, p98 = np.percentile(channel, (2, 98))
                channel = np.clip(channel, p2, p98)
                c_min, c_max = channel.min(), channel.max()
                if c_max - c_min > 1e-6:
                    image[:, :, c] = (channel - c_min) / (c_max - c_min)
        
        # Normalize mask to 0-1
        mask = (mask > 127).astype(np.float32)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
            
            # Ensure mask has channel dimension (1, H, W)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
        else:
            # Convert to tensors
            image = torch.from_numpy(image).permute(2, 0, 1).float()  # (C, H, W)
            mask = torch.from_numpy(mask).unsqueeze(0).float()  # (1, H, W)
        
        return image, mask


class Trainer:
    """
    Training manager cho Model 1
    """
    
    def __init__(self, config: dict, manifest_csv: str):
        """
        Args:
            config: Training configuration
            manifest_csv: Path to manifest CSV (image_path, mask_path)
        """
        self.config = config
        self.manifest_csv = manifest_csv
        
        # Set random seed
        self.set_seed(config.get('seed', 42))
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Create output directories
        self.checkpoint_dir = Path(config['checkpointing']['save_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model, datasets, optimizer, etc.
        self.build_datasets()
        self.build_model()
        self.build_optimizer()
        self.build_loss()
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.train_losses = []
        self.val_metrics = []
        
    def set_seed(self, seed: int):
        """Set random seed for reproducibility"""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def build_datasets(self):
        """Build train and validation datasets"""
        logger.info("Building datasets...")
        
        # Read manifest
        df = pd.read_csv(self.manifest_csv)
        logger.info(f"Total samples: {len(df)}")
        
        # Extract paths
        image_paths = df['image_path'].tolist()
        mask_paths = df['mask_path'].tolist()
        
        # Split train/val
        val_split = self.config['data'].get('val_split', 0.2)
        n_val = int(len(df) * val_split)
        n_train = len(df) - n_val
        
        indices = np.arange(len(df))
        np.random.shuffle(indices)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_image_paths = [image_paths[i] for i in train_indices]
        train_mask_paths = [mask_paths[i] for i in train_indices]
        val_image_paths = [image_paths[i] for i in val_indices]
        val_mask_paths = [mask_paths[i] for i in val_indices]
        
        logger.info(f"Train samples: {len(train_image_paths)}")
        logger.info(f"Val samples: {len(val_image_paths)}")
        
        # Create datasets
        train_transform = get_training_augmentation(image_size=256)
        val_transform = get_validation_augmentation(image_size=256)
        
        self.train_dataset = ManifestDataset(
            train_image_paths, train_mask_paths, 
            transform=train_transform, normalize=True
        )
        self.val_dataset = ManifestDataset(
            val_image_paths, val_mask_paths,
            transform=val_transform, normalize=True
        )
        
        # Create dataloaders - SET num_workers=0 for Windows
        batch_size = self.config['training']['batch_size']
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Windows multiprocessing fix
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Windows multiprocessing fix
            pin_memory=True
        )
    
    def build_model(self):
        """Build Model 1 (U-Net)"""
        logger.info("Building model...")
        
        self.model = UNetFlowerDetector(
            encoder_name=self.config['model']['encoder_name'],
            encoder_weights=self.config['model']['encoder_weights'],
            in_channels=self.config['data']['in_channels'],
            classes=self.config['model']['classes']
        ).to(self.device)
        
        # Count parameters
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model parameters: {n_params:,}")
    
    def build_optimizer(self):
        """Build optimizer and scheduler"""
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        
        logger.info(f"Optimizer: AdamW (lr={lr}, weight_decay={weight_decay})")
    
    def build_loss(self):
        """Build loss function"""
        self.criterion = CombinedLoss(
            bce_weight=self.config['training']['loss_weights']['bce'],
            dice_weight=self.config['training']['loss_weights']['dice']
        )
        logger.info("Loss: Combined BCE + Dice")
    
    def train_epoch(self) -> float:
        """Train one epoch"""
        self.model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            logits = self.model(images)
            
            # Compute loss
            loss_dict = self.criterion(logits, masks)
            loss = loss_dict['loss']
            
            # Backward
            loss.backward()
            
            # Gradient clipping
            if self.config['training'].get('gradient_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )
            
            self.optimizer.step()
            
            # Update progress
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        return epoch_loss / len(self.train_loader)
    
    def validate(self) -> dict:
        """Validate model"""
        self.model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc="Validation"):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward
                logits = self.model(images)
                
                # Compute loss
                loss_dict = self.criterion(logits, masks)
                val_loss += loss_dict['loss'].item()
                
                # Get predictions
                preds = torch.sigmoid(logits) > 0.5
                
                all_preds.append(preds.cpu().numpy())
                all_targets.append(masks.cpu().numpy())
        
        # Compute metrics
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        metrics = self.compute_metrics(all_preds, all_targets)
        metrics['val_loss'] = val_loss / len(self.val_loader)
        
        return metrics
    
    def compute_metrics(self, preds: np.ndarray, targets: np.ndarray) -> dict:
        """Compute IoU, Dice, Precision, Recall, F1"""
        # Flatten
        preds = preds.flatten()
        targets = targets.flatten()
        
        # Compute metrics
        intersection = (preds * targets).sum()
        union = preds.sum() + targets.sum() - intersection
        
        iou = (intersection + 1e-6) / (union + 1e-6)
        dice = (2 * intersection + 1e-6) / (preds.sum() + targets.sum() + 1e-6)
        
        tp = intersection
        fp = preds.sum() - intersection
        fn = targets.sum() - intersection
        
        precision = (tp + 1e-6) / (tp + fp + 1e-6)
        recall = (tp + 1e-6) / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        return {
            'iou': float(iou),
            'dice': float(dice),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1)
        }
    
    def save_checkpoint(self, metrics: dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        # Save latest
        latest_path = self.checkpoint_dir / 'latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            logger.info(f"✅ Saved best model (IoU: {metrics['iou']:.4f})")
    
    def train(self):
        """Main training loop"""
        logger.info("\n" + "="*60)
        logger.info("Starting Training")
        logger.info("="*60)
        
        max_epochs = self.config['training']['max_epochs']
        patience = self.config['training']['early_stopping_patience']
        patience_counter = 0
        
        for epoch in range(max_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            metrics = self.validate()
            self.val_metrics.append(metrics)
            
            # Logging
            logger.info(f"\nEpoch {epoch+1}/{max_epochs}")
            logger.info(f"  Train Loss: {train_loss:.4f}")
            logger.info(f"  Val Loss: {metrics['val_loss']:.4f}")
            logger.info(f"  IoU: {metrics['iou']:.4f}")
            logger.info(f"  Dice: {metrics['dice']:.4f}")
            logger.info(f"  F1: {metrics['f1']:.4f}")
            
            # Update scheduler
            self.scheduler.step(metrics['val_loss'])
            
            # Save checkpoint
            is_best = metrics['iou'] > self.best_metric
            if is_best:
                self.best_metric = metrics['iou']
                patience_counter = 0
            else:
                patience_counter += 1
            
            self.save_checkpoint(metrics, is_best=is_best)
            
            # Early stopping
            if patience_counter >= patience:
                logger.info(f"\n⏹️  Early stopping triggered (patience={patience})")
                break
        
        logger.info("\n" + "="*60)
        logger.info("Training Completed!")
        logger.info(f"Best IoU: {self.best_metric:.4f}")
        logger.info(f"Best model saved: {self.checkpoint_dir / 'best.pt'}")
        logger.info("="*60)


def main():
    parser = argparse.ArgumentParser(description="Train Model 1 (U-Net)")
    parser.add_argument('--manifest', type=str, required=True,
                        help='Path to training manifest CSV')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                        help='Path to training config')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Check manifest exists
    if not Path(args.manifest).exists():
        logger.error(f"❌ Manifest not found: {args.manifest}")
        sys.exit(1)
    
    # Create trainer and train
    trainer = Trainer(config=config, manifest_csv=args.manifest)
    trainer.train()


if __name__ == "__main__":
    main()
