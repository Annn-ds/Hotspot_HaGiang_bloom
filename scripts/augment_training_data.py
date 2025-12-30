"""
Data Augmentation for Training Dataset
Tăng số lượng training samples từ 6 → 60+ samples
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pathlib import Path
import cv2
from typing import List, Tuple
import logging
from tqdm import tqdm
import albumentations as A

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingDataAugmenter:
    """
    Augment training data với các transformations phù hợp cho satellite imagery
    """
    
    def __init__(self, 
                 images_dir: str = "data/processed/training/images",
                 masks_dir: str = "data/processed/training/masks",
                 output_images_dir: str = "data/processed/training/images_augmented",
                 output_masks_dir: str = "data/processed/training/masks_augmented"):
        """
        Args:
            images_dir: Directory chứa original images
            masks_dir: Directory chứa original masks
            output_images_dir: Directory lưu augmented images
            output_masks_dir: Directory lưu augmented masks
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.output_images_dir = Path(output_images_dir)
        self.output_masks_dir = Path(output_masks_dir)
        
        # Create output directories
        self.output_images_dir.mkdir(parents=True, exist_ok=True)
        self.output_masks_dir.mkdir(parents=True, exist_ok=True)
        
        # Define augmentation pipeline
        # ⚠️ CHÚ Ý: Chỉ dùng geometric transforms cho satellite imagery
        self.transform = A.Compose([
            # Flip và transpose
            A.OneOf([
                A.HorizontalFlip(p=1.0),
                A.VerticalFlip(p=1.0),
                A.Transpose(p=1.0),
            ], p=0.5),
            
            # Rotation (90, 180, 270 degrees)
            A.RandomRotate90(p=0.5),
            
            # Small rotation + scale
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                shear=(-5, 5),
                mode=cv2.BORDER_CONSTANT,
                p=0.5
            ),
        ])
        
        logger.info("Augmentation pipeline initialized")
        logger.info(f"  Input images: {self.images_dir}")
        logger.info(f"  Input masks: {self.masks_dir}")
        logger.info(f"  Output images: {self.output_images_dir}")
        logger.info(f"  Output masks: {self.output_masks_dir}")
    
    def augment_single_pair(
        self,
        image_path: Path,
        mask_path: Path,
        num_augmentations: int = 10
    ) -> List[Tuple[str, str]]:
        """
        Augment một image-mask pair
        
        Args:
            image_path: Path to original image (7-channel GeoTIFF)
            mask_path: Path to original mask (PNG)
            num_augmentations: Số lượng augmented samples cần tạo
            
        Returns:
            List of (augmented_image_path, augmented_mask_path)
        """
        augmented_pairs = []
        
        # Read original image (7 channels)
        with rasterio.open(image_path) as src:
            image = src.read()  # (7, H, W)
            profile = src.profile.copy()
        
        # Transpose to (H, W, 7) for albumentations
        image = np.transpose(image, (1, 2, 0))  # (H, W, 7)
        
        # Read mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            logger.warning(f"⚠️  Mask not found or invalid: {mask_path}")
            return []
        
        # Get base filename (without extension)
        base_name = image_path.stem  # e.g., 'ha_giang_small_test_0000'
        
        # Generate augmentations
        for i in range(num_augmentations):
            try:
                # Apply transformation
                transformed = self.transform(image=image, mask=mask)
                aug_image = transformed['image']  # (H, W, 7)
                aug_mask = transformed['mask']    # (H, W)
                
                # Resize if needed (in case of crop)
                if aug_image.shape[:2] != (256, 256):
                    aug_image = cv2.resize(aug_image, (256, 256), interpolation=cv2.INTER_LINEAR)
                    aug_mask = cv2.resize(aug_mask, (256, 256), interpolation=cv2.INTER_NEAREST)
                
                # Save augmented image (GeoTIFF)
                aug_image_name = f"{base_name}_aug{i:02d}.tif"
                aug_image_path = self.output_images_dir / aug_image_name
                
                aug_image_transposed = np.transpose(aug_image, (2, 0, 1))  # (7, H, W)
                
                with rasterio.open(aug_image_path, 'w', **profile) as dst:
                    dst.write(aug_image_transposed)
                
                # Save augmented mask (PNG)
                aug_mask_name = f"{base_name}_aug{i:02d}.png"
                aug_mask_path = self.output_masks_dir / aug_mask_name
                cv2.imwrite(str(aug_mask_path), aug_mask)
                
                augmented_pairs.append((str(aug_image_path), str(aug_mask_path)))
                
            except Exception as e:
                logger.warning(f"⚠️  Failed to augment {base_name} (iteration {i}): {e}")
                continue
        
        return augmented_pairs
    
    def augment_dataset(
        self,
        manifest_csv: str = "data/processed/training/training_manifest.csv",
        num_augmentations_per_sample: int = 10,
        output_manifest_csv: str = "data/processed/training/training_manifest_augmented.csv"
    ):
        """
        Augment toàn bộ dataset
        
        Args:
            manifest_csv: Path to original manifest
            num_augmentations_per_sample: Số augmented samples cho mỗi original sample
            output_manifest_csv: Path to save augmented manifest
        """
        # Read original manifest
        df = pd.read_csv(manifest_csv)
        logger.info(f"Original dataset: {len(df)} samples")
        
        all_augmented_pairs = []
        
        # Copy original samples to output directories
        logger.info("Copying original samples...")
        for idx, row in df.iterrows():
            image_path = Path(row['image_path'])
            mask_path = Path(row['mask_path'])
            
            # Copy original image
            if image_path.exists():
                output_image = self.output_images_dir / image_path.name
                if not output_image.exists():
                    import shutil
                    shutil.copy2(image_path, output_image)
                
                # Copy original mask
                if mask_path.exists():
                    output_mask = self.output_masks_dir / mask_path.name
                    if not output_mask.exists():
                        shutil.copy2(mask_path, output_mask)
                    
                    all_augmented_pairs.append((str(output_image), str(output_mask)))
        
        logger.info(f"Copied {len(all_augmented_pairs)} original samples")
        
        # Augment each sample
        logger.info(f"\nGenerating {num_augmentations_per_sample} augmentations per sample...")
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Augmenting"):
            image_path = Path(row['image_path'])
            mask_path = Path(row['mask_path'])
            
            if not image_path.exists() or not mask_path.exists():
                logger.warning(f"⚠️  Skipping {image_path.name}: missing files")
                continue
            
            augmented = self.augment_single_pair(
                image_path=image_path,
                mask_path=mask_path,
                num_augmentations=num_augmentations_per_sample
            )
            
            all_augmented_pairs.extend(augmented)
        
        # Create augmented manifest
        df_augmented = pd.DataFrame(all_augmented_pairs, columns=['image_path', 'mask_path'])
        df_augmented.to_csv(output_manifest_csv, index=False)
        
        logger.info(f"\n✅ Augmentation COMPLETED!")
        logger.info(f"  Original samples: {len(df)}")
        logger.info(f"  Augmented samples: {len(df_augmented)}")
        logger.info(f"  Increase: {len(df_augmented) / len(df):.1f}x")
        logger.info(f"  Manifest saved: {output_manifest_csv}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Augment training dataset")
    parser.add_argument('--manifest', type=str, 
                        default='data/processed/training/training_manifest.csv',
                        help='Path to original manifest CSV')
    parser.add_argument('--num-aug', type=int, default=10,
                        help='Number of augmentations per sample (default: 10)')
    parser.add_argument('--output-manifest', type=str,
                        default='data/processed/training/training_manifest_augmented.csv',
                        help='Path to save augmented manifest')
    
    args = parser.parse_args()
    
    # Check if albumentations is installed
    try:
        import albumentations
    except ImportError:
        logger.error("❌ albumentations not installed!")
        logger.error("   Install: pip install albumentations")
        sys.exit(1)
    
    # Run augmentation
    augmenter = TrainingDataAugmenter()
    augmenter.augment_dataset(
        manifest_csv=args.manifest,
        num_augmentations_per_sample=args.num_aug,
        output_manifest_csv=args.output_manifest
    )
    
    logger.info("\n📝 NEXT: Train Model 1 with augmented data")
    logger.info("   python scripts/train_model1.py --manifest data/processed/training/training_manifest_augmented.csv")


if __name__ == "__main__":
    main()
