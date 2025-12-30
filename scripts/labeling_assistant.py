"""
Labeling Assistant - Tự động generate pseudo-labels dựa trên ARI_proxy threshold
Giúp tăng tốc quá trình labeling thủ công
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import rasterio
import cv2
from pathlib import Path
from typing import Tuple
import logging
import argparse
from tqdm import tqdm
from scipy import ndimage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LabelingAssistant:
    """
    Tự động tạo pseudo-labels cho hotspot detection
    """
    
    def __init__(
        self,
        ari_channel_index: int = 4,  # ARI_proxy là channel thứ 4 (0-indexed)
        ari_threshold_percentile: float = 85.0,
        min_blob_size: int = 50,
        max_blob_size: int = 10000
    ):
        """
        Args:
            ari_channel_index: Index của ARI_proxy channel trong 7-channel image
            ari_threshold_percentile: Percentile threshold cho ARI_proxy
            min_blob_size: Minimum blob size (pixels) để loại bỏ noise
            max_blob_size: Maximum blob size (pixels) để loại bỏ false positives lớn
        """
        self.ari_idx = ari_channel_index
        self.ari_percentile = ari_threshold_percentile
        self.min_blob_size = min_blob_size
        self.max_blob_size = max_blob_size
        
        logger.info(f"Labeling Assistant Configuration:")
        logger.info(f"  ARI channel index: {self.ari_idx}")
        logger.info(f"  ARI percentile threshold: {self.ari_percentile}")
        logger.info(f"  Blob size range: {self.min_blob_size} - {self.max_blob_size} pixels")
    
    def generate_pseudo_mask(self, image_path: str) -> np.ndarray:
        """
        Tạo pseudo-mask từ 7-channel image
        
        Args:
            image_path: Path to 7-channel GeoTIFF
            
        Returns:
            Binary mask (H, W) với values 0 (background) và 255 (hotspot)
        """
        with rasterio.open(image_path) as src:
            data = src.read()  # (channels, H, W)
            height, width = src.height, src.width
        
        # Extract ARI_proxy channel
        ari = data[self.ari_idx, :, :]
        
        # Handle NaN/Inf
        ari = np.nan_to_num(ari, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Compute adaptive threshold
        threshold = np.percentile(ari[ari > 0], self.ari_percentile)
        
        # Create binary mask
        mask = (ari > threshold).astype(np.uint8)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Filter by blob size
        mask = self._filter_blobs_by_size(mask)
        
        # Convert to 0/255
        mask = (mask * 255).astype(np.uint8)
        
        return mask
    
    def _filter_blobs_by_size(self, binary_mask: np.ndarray) -> np.ndarray:
        """
        Loại bỏ blobs quá nhỏ hoặc quá lớn
        
        Args:
            binary_mask: Binary mask (0 or 1)
            
        Returns:
            Filtered binary mask
        """
        # Label connected components
        labeled, num_features = ndimage.label(binary_mask)
        
        # Filter by size
        filtered = np.zeros_like(binary_mask)
        
        for label_id in range(1, num_features + 1):
            blob = (labeled == label_id)
            blob_size = np.sum(blob)
            
            if self.min_blob_size <= blob_size <= self.max_blob_size:
                filtered[blob] = 1
        
        return filtered
    
    def process_manifest(
        self,
        manifest_csv: str,
        overwrite: bool = False,
        quality_check: bool = True
    ):
        """
        Process toàn bộ training manifest và tạo pseudo-masks
        
        Args:
            manifest_csv: Path to training_manifest.csv
            overwrite: Overwrite existing masks
            quality_check: Perform quality check (lưu statistics)
        """
        logger.info(f"Processing manifest: {manifest_csv}")
        
        df = pd.read_csv(manifest_csv)
        logger.info(f"Total images: {len(df)}")
        
        stats = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating pseudo-masks"):
            image_path = row['image_path']
            mask_path = row['mask_path']
            
            # Skip if mask exists and not overwrite
            if Path(mask_path).exists() and not overwrite:
                continue
            
            # Generate mask
            try:
                pseudo_mask = self.generate_pseudo_mask(image_path)
                
                # Save mask
                cv2.imwrite(mask_path, pseudo_mask)
                
                # Quality check
                if quality_check:
                    hotspot_percentage = (np.sum(pseudo_mask > 0) / pseudo_mask.size) * 100
                    num_blobs = len(np.unique(ndimage.label(pseudo_mask > 0)[0])) - 1
                    
                    stats.append({
                        'image_path': image_path,
                        'mask_path': mask_path,
                        'hotspot_percentage': hotspot_percentage,
                        'num_blobs': num_blobs
                    })
            
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
        
        logger.info(f"✅ Generated {len(stats)} pseudo-masks")
        
        # Save quality report
        if quality_check and stats:
            stats_df = pd.DataFrame(stats)
            stats_path = Path(manifest_csv).parent / "pseudo_label_quality_report.csv"
            stats_df.to_csv(stats_path, index=False)
            
            logger.info(f"\n=== Quality Statistics ===")
            logger.info(f"Mean hotspot coverage: {stats_df['hotspot_percentage'].mean():.2f}%")
            logger.info(f"Mean blobs per image: {stats_df['num_blobs'].mean():.1f}")
            logger.info(f"Quality report saved: {stats_path}")
    
    def visualize_samples(
        self,
        manifest_csv: str,
        n_samples: int = 5,
        output_dir: str = "data/processed/training/visualization"
    ):
        """
        Tạo visualizations để kiểm tra chất lượng pseudo-labels
        
        Args:
            manifest_csv: Path to manifest
            n_samples: Số samples để visualize
            output_dir: Output directory
        """
        import matplotlib.pyplot as plt
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df = pd.read_csv(manifest_csv)
        samples = df.sample(min(n_samples, len(df)))
        
        for idx, row in samples.iterrows():
            image_path = row['image_path']
            mask_path = row['mask_path']
            
            if not Path(mask_path).exists():
                continue
            
            # Read image (use RGB visualization)
            with rasterio.open(image_path) as src:
                # Channels: [B3, B4, B5, B8, ARI_proxy, NDVI, EVI]
                # RGB visualization: B4(Red), B3(Green), B2 not available -> use B8(NIR) as Blue
                red = src.read(2)    # B4
                green = src.read(1)  # B3
                nir = src.read(4)    # B8
                
                # Normalize to 0-255
                def normalize(band):
                    p2, p98 = np.percentile(band[band > 0], (2, 98))
                    band = np.clip(band, p2, p98)
                    band = ((band - p2) / (p98 - p2) * 255).astype(np.uint8)
                    return band
                
                rgb = np.dstack([normalize(red), normalize(green), normalize(nir)])
            
            # Read mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Create overlay
            overlay = rgb.copy()
            overlay[mask > 0] = [255, 0, 0]  # Red overlay for hotspots
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(rgb)
            axes[0].set_title('RGB Composite (R:B4, G:B3, B:NIR)')
            axes[0].axis('off')
            
            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title('Pseudo-label Mask')
            axes[1].axis('off')
            
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay (Red = Hotspot)')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            output_path = output_dir / f"sample_{Path(image_path).stem}.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Saved visualization: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate pseudo-labels for training data")
    parser.add_argument('--manifest', type=str, 
                        default='data/processed/training/training_manifest.csv',
                        help='Path to training manifest CSV')
    parser.add_argument('--ari-percentile', type=float, default=85.0,
                        help='Percentile threshold for ARI_proxy (default 85)')
    parser.add_argument('--min-blob-size', type=int, default=50,
                        help='Minimum blob size in pixels (default 50)')
    parser.add_argument('--max-blob-size', type=int, default=10000,
                        help='Maximum blob size in pixels (default 10000)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing masks')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization samples')
    parser.add_argument('--n-samples', type=int, default=10,
                        help='Number of samples to visualize (default 10)')
    
    args = parser.parse_args()
    
    # Initialize assistant
    assistant = LabelingAssistant(
        ari_channel_index=4,
        ari_threshold_percentile=args.ari_percentile,
        min_blob_size=args.min_blob_size,
        max_blob_size=args.max_blob_size
    )
    
    # Generate pseudo-masks
    assistant.process_manifest(
        manifest_csv=args.manifest,
        overwrite=args.overwrite,
        quality_check=True
    )
    
    # Visualize if requested
    if args.visualize:
        logger.info("\nGenerating visualizations...")
        assistant.visualize_samples(
            manifest_csv=args.manifest,
            n_samples=args.n_samples
        )
    
    logger.info("\n✅ Pseudo-labeling COMPLETED!")
    logger.info("\n📝 NEXT STEPS:")
    logger.info("1. Review generated masks in data/processed/training/masks/")
    logger.info("2. Check quality report: data/processed/training/pseudo_label_quality_report.csv")
    logger.info("3. Manually refine masks using:")
    logger.info("   - QGIS: Load GeoTIFF + PNG mask as layers")
    logger.info("   - Labelbox/CVAT: For batch annotation")
    logger.info("4. Once satisfied, train Model 1:")
    logger.info("   python scripts/train_model1.py --config configs/training_config.yaml")


if __name__ == "__main__":
    main()
