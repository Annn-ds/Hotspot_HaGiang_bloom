"""
Quick Start: Tăng training samples từ 6 → 66 trong 2 phút
Workflow: Synthetic masks → Augmentation → Ready to train
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def print_banner(text):
    """Print colorful banner"""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")


def main():
    print_banner("🚀 QUICK START: Tăng Training Samples 6 → 66")
    
    # Check if original data exists
    manifest_path = Path("data/processed/training/training_manifest.csv")
    if not manifest_path.exists():
        logger.error("❌ Training manifest not found!")
        logger.error("   Run: python scripts/prepare_training_data.py")
        sys.exit(1)
    
    import pandas as pd
    df = pd.read_csv(manifest_path)
    logger.info(f"✅ Found {len(df)} original training samples")
    
    # STEP 1: Generate synthetic masks
    print_banner("STEP 1/2: Generating Synthetic Masks (NDVI-based)")
    
    try:
        from scripts.generate_synthetic_masks import SyntheticDataGenerator
        generator = SyntheticDataGenerator()
        generator.generate_masks_for_dataset(
            manifest_csv=str(manifest_path),
            ndvi_threshold=0.3,
            overwrite=True
        )
    except Exception as e:
        logger.error(f"❌ Failed to generate synthetic masks: {e}")
        logger.error("   Make sure opencv-python is installed: pip install opencv-python")
        sys.exit(1)
    
    # STEP 2: Augment data
    print_banner("STEP 2/2: Augmenting Data (10x)")
    
    try:
        from scripts.augment_training_data import TrainingDataAugmenter
        augmenter = TrainingDataAugmenter()
        augmenter.augment_dataset(
            manifest_csv=str(manifest_path),
            num_augmentations_per_sample=10,
            output_manifest_csv='data/processed/training/training_manifest_augmented.csv'
        )
    except ImportError:
        logger.error("❌ albumentations not installed!")
        logger.error("   Install: pip install albumentations")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Failed to augment data: {e}")
        sys.exit(1)
    
    # Summary
    print_banner("✅ QUICK START COMPLETED!")
    
    df_aug = pd.read_csv('data/processed/training/training_manifest_augmented.csv')
    
    logger.info("📊 Dataset Statistics:")
    logger.info(f"   Original samples: {len(df)}")
    logger.info(f"   Augmented samples: {len(df_aug)}")
    logger.info(f"   Increase: {len(df_aug) / len(df):.1f}x")
    logger.info("")
    logger.info("📁 Output Locations:")
    logger.info(f"   Images: data/processed/training/images_augmented/")
    logger.info(f"   Masks: data/processed/training/masks_augmented/")
    logger.info(f"   Manifest: data/processed/training/training_manifest_augmented.csv")
    logger.info("")
    logger.info("📝 NEXT STEPS:")
    logger.info("   1. Inspect augmented samples (optional):")
    logger.info("      python scripts/visualize_training_data.py")
    logger.info("")
    logger.info("   2. Train Model 1:")
    logger.info("      python scripts/train_model1.py --manifest data/processed/training/training_manifest_augmented.csv")
    logger.info("")
    logger.info("   3. (Optional) Download more areas for diversity:")
    logger.info("      python scripts/download_more_training_areas.py")
    logger.info("")
    logger.info("🎯 You're ready to train! 🚀")


if __name__ == "__main__":
    main()
