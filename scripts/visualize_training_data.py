"""
Visualize Training Data
Kiểm tra chất lượng của augmented samples
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import rasterio
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import random
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def visualize_sample(image_path: str, mask_path: str, title: str = ""):
    """
    Visualize one image-mask pair
    
    Args:
        image_path: Path to 7-channel GeoTIFF
        mask_path: Path to mask PNG
        title: Plot title
    """
    # Read image (7 channels)
    with rasterio.open(image_path) as src:
        image = src.read()  # (7, H, W)
    
    # Read mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Create RGB composite (NIR-R-G)
    rgb = np.stack([
        image[3],  # NIR → Red channel
        image[2],  # Red → Green channel
        image[1],  # Green → Blue channel
    ], axis=0)
    
    # Normalize to 0-1
    rgb = np.transpose(rgb, (1, 2, 0))
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    rgb = np.clip(rgb, 0, 1)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot RGB
    axes[0].imshow(rgb)
    axes[0].set_title('NIR-R-G Composite')
    axes[0].axis('off')
    
    # Plot mask
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Mask')
    axes[1].axis('off')
    
    # Plot overlay
    overlay = rgb.copy()
    mask_norm = mask / 255.0
    overlay[:, :, 0] = np.where(mask_norm > 0.5, 1.0, overlay[:, :, 0])  # Red overlay
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def visualize_grid(manifest_csv: str, num_samples: int = 9, random_samples: bool = True):
    """
    Visualize multiple samples in a grid
    
    Args:
        manifest_csv: Path to manifest CSV
        num_samples: Number of samples to visualize
        random_samples: Randomly sample or take first N?
    """
    df = pd.read_csv(manifest_csv)
    
    if random_samples:
        samples = df.sample(min(num_samples, len(df)))
    else:
        samples = df.head(num_samples)
    
    rows = int(np.ceil(np.sqrt(num_samples)))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for idx, (_, row) in enumerate(samples.iterrows()):
        if idx >= len(axes):
            break
        
        image_path = row['image_path']
        mask_path = row['mask_path']
        
        try:
            # Read image
            with rasterio.open(image_path) as src:
                image = src.read()
            
            # RGB composite
            rgb = np.stack([image[3], image[2], image[1]], axis=0)
            rgb = np.transpose(rgb, (1, 2, 0))
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
            
            # Read mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Overlay
            overlay = rgb.copy()
            if mask is not None:
                mask_norm = mask / 255.0
                overlay[:, :, 0] = np.where(mask_norm > 0.5, 1.0, overlay[:, :, 0])
            
            axes[idx].imshow(overlay)
            axes[idx].set_title(Path(image_path).stem, fontsize=8)
            axes[idx].axis('off')
            
        except Exception as e:
            logger.warning(f"Failed to load {image_path}: {e}")
            axes[idx].text(0.5, 0.5, 'Failed to load', 
                          ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].axis('off')
    
    # Hide remaining axes
    for idx in range(len(samples), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig


def compute_statistics(manifest_csv: str):
    """
    Compute dataset statistics
    
    Args:
        manifest_csv: Path to manifest CSV
    """
    df = pd.read_csv(manifest_csv)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Dataset Statistics: {Path(manifest_csv).name}")
    logger.info(f"{'='*60}")
    logger.info(f"Total samples: {len(df)}")
    
    # Check mask coverage
    positive_pixels = []
    total_pixels = []
    
    for idx, row in df.iterrows():
        mask_path = row['mask_path']
        if Path(mask_path).exists():
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                positive_pixels.append((mask > 127).sum())
                total_pixels.append(mask.size)
    
    if positive_pixels:
        avg_coverage = np.mean(positive_pixels) / np.mean(total_pixels) * 100
        logger.info(f"Average mask coverage: {avg_coverage:.2f}%")
        logger.info(f"Samples with masks: {len(positive_pixels)}/{len(df)}")
    
    logger.info(f"{'='*60}\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Visualize training data")
    parser.add_argument('--manifest', type=str,
                        default='data/processed/training/training_manifest_augmented.csv',
                        help='Path to manifest CSV')
    parser.add_argument('--num-samples', type=int, default=9,
                        help='Number of samples to visualize')
    parser.add_argument('--save', action='store_true',
                        help='Save plots to outputs/visualizations/')
    
    args = parser.parse_args()
    
    if not Path(args.manifest).exists():
        logger.error(f"❌ Manifest not found: {args.manifest}")
        sys.exit(1)
    
    # Compute statistics
    compute_statistics(args.manifest)
    
    # Visualize grid
    logger.info(f"Visualizing {args.num_samples} random samples...")
    fig = visualize_grid(
        manifest_csv=args.manifest,
        num_samples=args.num_samples,
        random_samples=True
    )
    
    if args.save:
        output_dir = Path('outputs/visualizations')
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"training_samples_{Path(args.manifest).stem}.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"✅ Saved: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    main()
