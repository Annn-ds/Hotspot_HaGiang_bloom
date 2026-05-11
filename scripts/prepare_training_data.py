"""
Prepare Training Data for Model 1
Download Sentinel-2 từ GEE, export 7-channel GeoTIFF, tạo structure cho training
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pathlib import Path
import cv2
from typing import List, Dict, Tuple
import logging
import argparse
from tqdm import tqdm

from src.data.gee_sentinel2_processor import GEESentinel2Processor, create_aoi_from_bounds

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingDataPreparer:
    """
    Chuẩn bị dữ liệu training cho Model 1
    """
    
    def __init__(self, gee_project_id: str, output_base_dir: str = "data/processed/training"):
        """
        Args:
            gee_project_id: Google Cloud Project ID
            output_base_dir: Base directory cho training data
        """
        self.processor = GEESentinel2Processor(project_id=gee_project_id)
        self.output_base_dir = Path(output_base_dir)
        
        # Create directories
        self.images_dir = self.output_base_dir / "images"
        self.masks_dir = self.output_base_dir / "masks"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directories:")
        logger.info(f"  Images: {self.images_dir}")
        logger.info(f"  Masks: {self.masks_dir}")
    
    def download_composite_for_aoi(
        self,
        aoi_name: str,
        bbox: Tuple[float, float, float, float],
        start_date: str,
        end_date: str,
        scale: int = 10
    ) -> str:
        """
        Download 7-channel composite cho một AOI
        
        Args:
            aoi_name: Tên AOI (vd: 'ha_giang')
            bbox: (lon_min, lat_min, lon_max, lat_max)
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            scale: Resolution (meters)
            
        Returns:
            Path to downloaded GeoTIFF
        """
        logger.info(f"\n=== Downloading {aoi_name} ===")
        
        aoi = create_aoi_from_bounds(*bbox)
        output_path = self.output_base_dir / "raw_composites" / f"{aoi_name}_6ch.tif"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.exists():
            logger.info(f"⏭️  Composite already exists: {output_path}")
            return str(output_path)
        
        self.processor.export_6channel_geotiff(
            aoi=aoi,
            start_date=start_date,
            end_date=end_date,
            output_path=str(output_path),
            scale=scale,
            composite_method='median'
        )
        
        return str(output_path)
    
    def tile_large_image(
        self,
        image_path: str,
        tile_size: int = 256,
        overlap: int = 32,
        prefix: str = "tile"
    ) -> List[Tuple[str, str]]:
        """
        Chia ảnh lớn thành tiles 256x256 để training
        
        Args:
            image_path: Path to large GeoTIFF
            tile_size: Tile size (default 256)
            overlap: Overlap between tiles (default 32)
            prefix: Prefix cho tên file
            
        Returns:
            List of (image_tile_path, mask_tile_path) - mask_tile_path is empty initially
        """
        logger.info(f"Tiling {Path(image_path).name} into {tile_size}x{tile_size} tiles...")
        
        tiles = []
        
        with rasterio.open(image_path) as src:
            height, width = src.height, src.width
            channels = src.count
            
            logger.info(f"  Image shape: {height}x{width}x{channels}")
            
            stride = tile_size - overlap
            n_rows = (height - tile_size) // stride + 1
            n_cols = (width - tile_size) // stride + 1
            
            logger.info(f"  Generating {n_rows * n_cols} tiles (stride={stride})...")
            
            tile_idx = 0
            for row in range(n_rows):
                for col in range(n_cols):
                    y_start = row * stride
                    x_start = col * stride
                    
                    # Ensure we don't exceed boundaries
                    if y_start + tile_size > height:
                        y_start = height - tile_size
                    if x_start + tile_size > width:
                        x_start = width - tile_size
                    
                    # Read window
                    window = Window(x_start, y_start, tile_size, tile_size)
                    tile_data = src.read(window=window)  # (channels, H, W)
                    
                    # Check if tile has valid data (not all zeros)
                    if np.sum(tile_data) == 0:
                        continue
                    
                    # Save tile
                    tile_filename = f"{prefix}_{tile_idx:04d}.tif"
                    tile_path = self.images_dir / tile_filename
                    
                    # Write with same CRS and transform
                    transform = src.window_transform(window)
                    with rasterio.open(
                        tile_path,
                        'w',
                        driver='GTiff',
                        height=tile_size,
                        width=tile_size,
                        count=channels,
                        dtype=tile_data.dtype,
                        crs=src.crs,
                        transform=transform
                    ) as dst:
                        dst.write(tile_data)
                    
                    # Create empty mask path (will be filled by labeling assistant)
                    mask_filename = f"{prefix}_{tile_idx:04d}.png"
                    mask_path = self.masks_dir / mask_filename
                    
                    tiles.append((str(tile_path), str(mask_path)))
                    tile_idx += 1
        
        logger.info(f"✅ Generated {len(tiles)} tiles")
        return tiles
    
    def create_training_manifest(self, tiles: List[Tuple[str, str]], output_csv: str):
        """
        Tạo CSV manifest liệt kê image-mask pairs
        
        Args:
            tiles: List of (image_path, mask_path)
            output_csv: Path to save CSV
        """
        df = pd.DataFrame(tiles, columns=['image_path', 'mask_path'])
        df.to_csv(output_csv, index=False)
        logger.info(f"✅ Training manifest saved: {output_csv} ({len(df)} pairs)")


def main():
    parser = argparse.ArgumentParser(description="Prepare training data for Model 1")
    parser.add_argument('--gee-project', type=str, default='genial-upgrade-467713-n9',
                        help='Google Cloud Project ID')
    parser.add_argument('--output-dir', type=str, default='data/processed/training',
                        help='Output directory for training data')
    parser.add_argument('--config', type=str, default='configs/aoi_config.yaml',
                        help='AOI configuration file (optional)')
    parser.add_argument('--tile-size', type=int, default=256,
                        help='Tile size for training (default 256)')
    parser.add_argument('--overlap', type=int, default=32,
                        help='Overlap between tiles (default 32)')
    
    args = parser.parse_args()
    
    # Initialize preparer with output dir
    preparer = TrainingDataPreparer(gee_project_id=args.gee_project, output_base_dir=args.output_dir)
    
    # Define AOIs - CUSTOMIZE THIS
    # 🔥 BƯỚC 1: TEST VỚI VÙNG NHỎ + DATA GẦN ĐÂY
    aois = [
        {
            'name': 'ha_giang_small_test',
            'bbox': (105.0, 23.1, 105.15, 23.2),  # ✅ Small test area (~15×11 km)
            'start_date': '2022-01-01',  # ✅ Từ 2022 để đảm bảo có data
            'end_date': '2025-10-14',    # ✅ Đến hiện tại
            'description': 'Ha Giang Small Test Area (STEP 1)'
        },
        # Uncomment below for FULL area (after testing)
        # {
        #     'name': 'ha_giang_tam_giac_mach_full',
        #     'bbox': (104.948, 23.05, 105.45, 23.274),
        #     'start_date': '2024-10-01',
        #     'end_date': '2024-11-30',
        #     'description': 'Ha Giang Buckwheat Fields (FULL)'
        # },
    ]
    
    all_tiles = []
    
    # Download and tile each AOI
    for aoi in aois:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {aoi['name']} - {aoi['description']}")
        logger.info(f"{'='*60}")
        
        # Download composite
        composite_path = preparer.download_composite_for_aoi(
            aoi_name=aoi['name'],
            bbox=aoi['bbox'],
            start_date=aoi['start_date'],
            end_date=aoi['end_date'],
            scale=20  # ✅ GIẢM RESOLUTION: 20m thay vì 10m → Giảm 4x file size
        )
        
        # Tile the composite
        tiles = preparer.tile_large_image(
            image_path=composite_path,
            tile_size=args.tile_size,
            overlap=args.overlap,
            prefix=aoi['name']
        )
        
        all_tiles.extend(tiles)
    
    # Create manifest
    manifest_path = preparer.output_base_dir / "training_manifest.csv"
    preparer.create_training_manifest(all_tiles, str(manifest_path))
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Training data preparation COMPLETED!")
    logger.info(f"{'='*60}")
    logger.info(f"Total tiles: {len(all_tiles)}")
    logger.info(f"Images directory: {preparer.images_dir}")
    logger.info(f"Masks directory: {preparer.masks_dir}")
    logger.info(f"Manifest: {manifest_path}")
    logger.info("\n📝 NEXT STEPS:")
    logger.info("1. Run labeling assistant to generate pseudo-labels:")
    logger.info("   python scripts/labeling_assistant.py")
    logger.info("2. Manually refine masks using QGIS/Labelbox/CVAT")
    logger.info("3. Train Model 1:")
    logger.info("   python scripts/train_model1.py --config configs/training_config.yaml")


if __name__ == "__main__":
    main()
