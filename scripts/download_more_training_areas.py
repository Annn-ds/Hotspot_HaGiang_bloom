"""
Download More Training Areas
Tải thêm nhiều vùng để tăng training samples
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import logging
from scripts.prepare_training_data import TrainingDataPreparer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # Initialize preparer
    preparer = TrainingDataPreparer(gee_project_id='genial-upgrade-467713-n9')
    
    # ✅ NHIỀU VÙNG NHỎ KHÁC NHAU = ĐA DẠNG DATA HƠN
    aois = [
        # Vùng 1: Ha Giang (original)
        {
            'name': 'ha_giang_area1',
            'bbox': (105.0, 23.1, 105.15, 23.2),
            'start_date': '2022-01-01',
            'end_date': '2025-10-14',
            'description': 'Ha Giang Area 1'
        },
        # Vùng 2: Ha Giang North
        {
            'name': 'ha_giang_area2_north',
            'bbox': (105.0, 23.2, 105.15, 23.3),
            'start_date': '2022-01-01',
            'end_date': '2025-10-14',
            'description': 'Ha Giang Area 2 - North'
        },
        # Vùng 3: Ha Giang East
        {
            'name': 'ha_giang_area3_east',
            'bbox': (105.15, 23.1, 105.3, 23.2),
            'start_date': '2022-01-01',
            'end_date': '2025-10-14',
            'description': 'Ha Giang Area 3 - East'
        },
        # Vùng 4: Ha Giang West
        {
            'name': 'ha_giang_area4_west',
            'bbox': (104.85, 23.1, 105.0, 23.2),
            'start_date': '2022-01-01',
            'end_date': '2025-10-14',
            'description': 'Ha Giang Area 4 - West'
        },
        # Vùng 5: Moc Chau (Sơn La) - Different terrain
        {
            'name': 'moc_chau_area1',
            'bbox': (104.6, 20.8, 104.75, 20.9),
            'start_date': '2022-01-01',
            'end_date': '2025-10-14',
            'description': 'Moc Chau - Different Terrain'
        },
    ]
    
    all_tiles = []
    
    # Download and tile each AOI
    for aoi in aois:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {aoi['name']} - {aoi['description']}")
        logger.info(f"{'='*60}")
        
        try:
            # Download composite
            composite_path = preparer.download_composite_for_aoi(
                aoi_name=aoi['name'],
                bbox=aoi['bbox'],
                start_date=aoi['start_date'],
                end_date=aoi['end_date'],
                scale=20
            )
            
            # Tile the composite
            tiles = preparer.tile_large_image(
                image_path=composite_path,
                tile_size=256,
                overlap=32,
                prefix=aoi['name']
            )
            
            all_tiles.extend(tiles)
            
        except Exception as e:
            logger.error(f"❌ Failed to process {aoi['name']}: {e}")
            continue
    
    # Create manifest
    manifest_path = preparer.output_base_dir / "training_manifest_extended.csv"
    preparer.create_training_manifest(all_tiles, str(manifest_path))
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Extended training data preparation COMPLETED!")
    logger.info(f"{'='*60}")
    logger.info(f"Total tiles: {len(all_tiles)}")
    logger.info(f"Manifest: {manifest_path}")
    logger.info("\n📝 NEXT: Generate pseudo-labels")
    logger.info("   python scripts/labeling_assistant.py --manifest data/processed/training/training_manifest_extended.csv")


if __name__ == "__main__":
    main()
