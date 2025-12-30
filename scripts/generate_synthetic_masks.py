"""
Generate Synthetic Training Data
Tạo pseudo-labels tự động từ NDVI + spectral indices
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
import cv2
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """
    Tạo synthetic masks từ spectral indices
    """
    
    def __init__(self, 
                 images_dir: str = "data/processed/training/images",
                 masks_dir: str = "data/processed/training/masks"):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
    
    def compute_spectral_indices(self, image: np.ndarray) -> dict:
        """
        Compute spectral indices từ 7-channel image
        
        Args:
            image: (7, H, W) - [B2, B3, B4, B8, B5, B6, B7]
            
        Returns:
            dict of indices
        """
        # Extract bands
        blue = image[0].astype(np.float32)
        green = image[1].astype(np.float32)
        red = image[2].astype(np.float32)
        nir = image[3].astype(np.float32)
        re1 = image[4].astype(np.float32)
        re2 = image[5].astype(np.float32)
        re3 = image[6].astype(np.float32)
        
        # Avoid division by zero
        eps = 1e-8
        
        # NDVI: (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red + eps)
        
        # GNDVI: (NIR - Green) / (NIR + Green)
        gndvi = (nir - green) / (nir + green + eps)
        
        # NDRE: (NIR - RedEdge) / (NIR + RedEdge)
        ndre = (nir - re1) / (nir + re1 + eps)
        
        # EVI: 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
        evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1 + eps)
        
        # SAVI: (NIR - Red) / (NIR + Red + L) * (1 + L), L=0.5
        L = 0.5
        savi = (nir - red) / (nir + red + L + eps) * (1 + L)
        
        return {
            'ndvi': ndvi,
            'gndvi': gndvi,
            'ndre': ndre,
            'evi': evi,
            'savi': savi
        }
    
    def generate_mask_from_indices(
        self,
        indices: dict,
        ndvi_threshold: float = 0.3,
        gndvi_threshold: float = 0.25,
        evi_threshold: float = 0.2
    ) -> np.ndarray:
        """
        Tạo binary mask từ multiple indices
        
        Args:
            indices: Dict of spectral indices
            ndvi_threshold: NDVI threshold (higher = more vegetation)
            gndvi_threshold: GNDVI threshold
            evi_threshold: EVI threshold
            
        Returns:
            Binary mask (H, W) with 0/255
        """
        # Combine conditions (AND logic)
        mask = (
            (indices['ndvi'] > ndvi_threshold) &
            (indices['gndvi'] > gndvi_threshold) &
            (indices['evi'] > evi_threshold)
        ).astype(np.uint8)
        
        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # Remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill holes
        
        # Scale to 0-255
        mask = mask * 255
        
        return mask
    
    def generate_masks_for_dataset(
        self,
        manifest_csv: str = "data/processed/training/training_manifest.csv",
        ndvi_threshold: float = 0.3,
        overwrite: bool = False
    ):
        """
        Generate synthetic masks cho toàn bộ dataset
        
        Args:
            manifest_csv: Path to manifest CSV
            ndvi_threshold: NDVI threshold
            overwrite: Overwrite existing masks?
        """
        df = pd.read_csv(manifest_csv)
        logger.info(f"Generating synthetic masks for {len(df)} images...")
        
        stats = {'generated': 0, 'skipped': 0, 'failed': 0}
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating masks"):
            image_path = Path(row['image_path'])
            mask_path = Path(row['mask_path'])
            
            # Skip if mask exists and not overwriting
            if mask_path.exists() and not overwrite:
                stats['skipped'] += 1
                continue
            
            try:
                # Read image
                with rasterio.open(image_path) as src:
                    image = src.read()  # (7, H, W)
                
                # Compute indices
                indices = self.compute_spectral_indices(image)
                
                # Generate mask
                mask = self.generate_mask_from_indices(
                    indices=indices,
                    ndvi_threshold=ndvi_threshold
                )
                
                # Save mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_path), mask)
                
                stats['generated'] += 1
                
            except Exception as e:
                logger.warning(f"⚠️  Failed to generate mask for {image_path.name}: {e}")
                stats['failed'] += 1
                continue
        
        logger.info(f"\n✅ Synthetic mask generation COMPLETED!")
        logger.info(f"  Generated: {stats['generated']}")
        logger.info(f"  Skipped: {stats['skipped']}")
        logger.info(f"  Failed: {stats['failed']}")
        logger.info(f"\n📝 NEXT: Visually inspect masks and refine if needed")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic training masks")
    parser.add_argument('--manifest', type=str,
                        default='data/processed/training/training_manifest.csv',
                        help='Path to manifest CSV')
    parser.add_argument('--ndvi-threshold', type=float, default=0.3,
                        help='NDVI threshold for vegetation detection (default: 0.3)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing masks')
    
    args = parser.parse_args()
    
    generator = SyntheticDataGenerator()
    generator.generate_masks_for_dataset(
        manifest_csv=args.manifest,
        ndvi_threshold=args.ndvi_threshold,
        overwrite=args.overwrite
    )
    
    logger.info("\n📝 NEXT STEPS:")
    logger.info("1. Augment data:")
    logger.info("   python scripts/augment_training_data.py")
    logger.info("2. Train Model 1:")
    logger.info("   python scripts/train_model1.py")


if __name__ == "__main__":
    main()
