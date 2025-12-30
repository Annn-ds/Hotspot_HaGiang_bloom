"""
Create Demo Hotspots for Visualization Testing
Generate synthetic hotspot GeoJSON for testing visualization
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_demo_hotspots(
    num_hotspots: int = 50,
    bbox: tuple = (105.0, 23.1, 105.3, 23.3),  # Ha Giang area
    accept_ratio: float = 0.7,
    output_geojson: str = "outputs/geojson/demo_hotspots.geojson"
):
    """
    Create demo hotspot data for visualization testing
    
    Args:
        num_hotspots: Number of hotspots to generate
        bbox: (lon_min, lat_min, lon_max, lat_max)
        accept_ratio: Ratio of accepted hotspots (0-1)
        output_geojson: Output GeoJSON path
    """
    logger.info(f"Generating {num_hotspots} demo hotspots...")
    
    lon_min, lat_min, lon_max, lat_max = bbox
    
    # Generate random hotspot locations
    hotspots = []
    
    for i in range(num_hotspots):
        # Random location within bbox
        lon = np.random.uniform(lon_min, lon_max)
        lat = np.random.uniform(lat_min, lat_max)
        
        # Create small polygon (grid cell)
        cell_size = 0.01  # ~1km
        polygon = Polygon([
            (lon, lat),
            (lon + cell_size, lat),
            (lon + cell_size, lat + cell_size),
            (lon, lat + cell_size),
            (lon, lat)
        ])
        
        # Generate attributes
        is_accepted = np.random.random() < accept_ratio
        
        kq_score = np.random.uniform(80, 95) if is_accepted else np.random.uniform(60, 80)
        m_score = np.random.uniform(0.01, 0.05) if is_accepted else np.random.uniform(0.05, 0.15)
        confidence = np.random.uniform(0.7, 0.99) if is_accepted else np.random.uniform(0.3, 0.7)
        
        # Alpha values
        alpha_co2 = np.random.uniform(410, 420)
        alpha_temp = np.random.uniform(18, 25)
        alpha_humidity = np.random.uniform(60, 80)
        alpha_ndvi = np.random.uniform(0.5, 0.8)
        
        # Epsilon values
        epsilon_co2 = np.random.uniform(0.001, 0.01)
        epsilon_temp = np.random.uniform(0.001, 0.005)
        epsilon_humidity = np.random.uniform(0.001, 0.008)
        epsilon_ndvi = np.random.uniform(0.01, 0.05)
        
        hotspot = {
            'grid_cell_id': f'grid_{i//15}_{i%15}',
            'geometry': polygon,
            'decision': 'ACCEPT' if is_accepted else 'REJECT',
            'KQ': round(kq_score, 4),
            'M': round(m_score, 6),
            'confidence': round(confidence, 4),
            'threshold_min': 80.0,
            'threshold_max': 95.0,
            'reason': 'within_threshold' if is_accepted else 'below_min_threshold',
            'alpha_co2': round(alpha_co2, 2),
            'alpha_temperature': round(alpha_temp, 2),
            'alpha_humidity': round(alpha_humidity, 2),
            'alpha_ndvi': round(alpha_ndvi, 4),
            'epsilon_co2': round(epsilon_co2, 6),
            'epsilon_temperature': round(epsilon_temp, 6),
            'epsilon_humidity': round(epsilon_humidity, 6),
            'epsilon_ndvi': round(epsilon_ndvi, 6),
            'species_name': 'Buckwheat'
        }
        
        hotspots.append(hotspot)
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(hotspots, crs='EPSG:4326')
    
    # Save
    output_path = Path(output_geojson)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver='GeoJSON')
    
    logger.info(f"✅ Demo hotspots saved: {output_path}")
    logger.info(f"   Total: {len(gdf)}")
    logger.info(f"   Accepted: {(gdf['decision'] == 'ACCEPT').sum()}")
    logger.info(f"   Rejected: {(gdf['decision'] == 'REJECT').sum()}")
    
    return gdf


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Create demo hotspots for testing")
    parser.add_argument('--num', type=int, default=50,
                        help='Number of hotspots to generate')
    parser.add_argument('--accept-ratio', type=float, default=0.7,
                        help='Ratio of accepted hotspots (0-1)')
    parser.add_argument('--output', type=str,
                        default='outputs/geojson/demo_hotspots.geojson',
                        help='Output GeoJSON file')
    
    args = parser.parse_args()
    
    # Create demo hotspots
    gdf = create_demo_hotspots(
        num_hotspots=args.num,
        accept_ratio=args.accept_ratio,
        output_geojson=args.output
    )
    
    logger.info("\n📝 NEXT: Visualize the demo hotspots")
    logger.info(f"   python scripts/visualize_hotspots.py \\")
    logger.info(f"       --hotspots {args.output} \\")
    logger.info(f"       --satellite")


if __name__ == "__main__":
    main()
