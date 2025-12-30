"""
Quick Demo Pipeline - From Data to model.pt + hotspots.geojson
Sử dụng synthetic data để demo full workflow nhanh chóng
"""

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point
from pathlib import Path
import logging

# Set credentials
os.environ['EARTHDATA_USERNAME'] = 'thienan1010'
os.environ['EARTHDATA_PASSWORD'] = 'Binthienan10102006@@'
os.environ['EE_PROJECT_ID'] = 'genial-upgrade-467713-n9'

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def step1_create_grid():
    """Bước 1: Tạo grid cells"""
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Creating Grid Cells")
    logger.info("="*80)
    
    # Ha Giang region
    lon_min, lat_min, lon_max, lat_max = 104.5, 22.0, 106.0, 23.5
    cell_size = 0.1
    
    lons = np.arange(lon_min, lon_max, cell_size)
    lats = np.arange(lat_min, lat_max, cell_size)
    
    grid_cells = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            poly = Polygon([
                (lon, lat),
                (lon + cell_size, lat),
                (lon + cell_size, lat + cell_size),
                (lon, lat + cell_size)
            ])
            grid_cells.append({
                'geometry': poly,
                'grid_cell_id': f"grid_{i}_{j}",
                'lat_center': lat + cell_size/2,
                'lon_center': lon + cell_size/2
            })
    
    gdf = gpd.GeoDataFrame(grid_cells, crs='EPSG:4326')
    
    os.makedirs('data/grid', exist_ok=True)
    gdf.to_file('data/grid/master_grid.geojson', driver='GeoJSON')
    
    logger.info(f"✅ Created {len(gdf)} grid cells")
    logger.info(f"   Saved: data/grid/master_grid.geojson")
    return gdf

def step2_create_synthetic_env_data(grid_gdf):
    """Bước 2: Tạo synthetic environmental data"""
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Creating Synthetic Environmental Data")
    logger.info("="*80)
    
    np.random.seed(42)
    records = []
    
    for idx, cell in grid_gdf.iterrows():
        # Simulate realistic environmental conditions for buckwheat
        records.append({
            'grid_cell_id': cell['grid_cell_id'],
            'co2_alpha': np.random.normal(415, 5),  # ppm
            'co2_epsilon': np.random.uniform(0.02, 0.08),
            'temperature_alpha': np.random.normal(18, 3),  # °C (ideal for buckwheat)
            'temperature_epsilon': np.random.uniform(0.05, 0.15),
            'humidity_alpha': np.random.normal(70, 10),  # %
            'humidity_epsilon': np.random.uniform(0.05, 0.12),
            'ndvi_alpha': np.random.uniform(0.5, 0.8)  # Vegetation index
        })
    
    df = pd.DataFrame(records)
    
    os.makedirs('data/processed', exist_ok=True)
    df.to_parquet('data/processed/unified_dataset.parquet', index=False)
    
    logger.info(f"✅ Created environmental data for {len(df)} grid cells")
    logger.info(f"   Saved: data/processed/unified_dataset.parquet")
    logger.info(f"   Stats:")
    logger.info(f"     - CO2 mean: {df['co2_alpha'].mean():.2f} ppm")
    logger.info(f"     - Temperature mean: {df['temperature_alpha'].mean():.2f} °C")
    logger.info(f"     - Humidity mean: {df['humidity_alpha'].mean():.2f} %")
    
    return df

def step3_simulate_model1_detection(grid_gdf):
    """Bước 3: Simulate Model 1 hotspot detection"""
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Simulating Model 1 (U-Net) Hotspot Detection")
    logger.info("="*80)
    
    np.random.seed(42)
    
    # Simulate detecting 50-100 hotspots
    n_hotspots = np.random.randint(50, 100)
    hotspots = []
    
    for i in range(n_hotspots):
        # Random cell
        cell = grid_gdf.sample(1).iloc[0]
        
        # Create random polygon within cell
        lon_offset = np.random.uniform(0, 0.1)
        lat_offset = np.random.uniform(0, 0.1)
        size = np.random.uniform(0.01, 0.03)  # Small hotspot
        
        lon = cell['lon_center'] + lon_offset - 0.05
        lat = cell['lat_center'] + lat_offset - 0.05
        
        poly = Polygon([
            (lon, lat),
            (lon + size, lat),
            (lon + size, lat + size),
            (lon, lat + size)
        ])
        
        hotspots.append({
            'geometry': poly,
            'hotspot_id': f"HS_{i+1:04d}",
            'detection_confidence': np.random.uniform(0.7, 0.99),
            'area_km2': size * 111 * 111  # Approximate
        })
    
    logger.info(f"✅ Detected {len(hotspots)} candidate hotspots")
    logger.info(f"   Mean confidence: {np.mean([h['detection_confidence'] for h in hotspots]):.3f}")
    
    return hotspots

def step4_model2_validation(hotspots, env_data, grid_gdf):
    """Bước 4: Model 2 Environmental Validation"""
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Model 2 (Environmental Validator) - α/ε/M/KQ Algorithm")
    logger.info("="*80)
    
    # Buckwheat weights
    weights = {
        'co2': 0.15,
        'temperature': 0.40,
        'humidity': 0.25,
        'ndvi': 0.20
    }
    kq_min, kq_max = 0.60, 1.01
    
    validated_hotspots = []
    
    for hotspot in hotspots:
        centroid = hotspot['geometry'].centroid
        
        # Find containing grid cell
        grid_cell = grid_gdf[grid_gdf.contains(centroid)]
        if len(grid_cell) == 0:
            continue
        
        grid_id = grid_cell.iloc[0]['grid_cell_id']
        env_row = env_data[env_data['grid_cell_id'] == grid_id]
        
        if len(env_row) == 0:
            continue
        
        env = env_row.iloc[0]
        
        # Calculate M (instability score)
        M = env['co2_epsilon'] + env['temperature_epsilon'] + env['humidity_epsilon']
        
        # Calculate KQ score
        alphas = np.array([
            env['co2_alpha'],
            env['temperature_alpha'],
            env['humidity_alpha'],
            env['ndvi_alpha']
        ])
        
        # Normalize alphas
        normalized_alphas = alphas / alphas.sum()
        
        # Apply weights and instability penalty
        weighted = normalized_alphas * (1 - M) * np.array([
            weights['co2'],
            weights['temperature'],
            weights['humidity'],
            weights['ndvi']
        ])
        
        KQ = weighted.sum() * alphas.mean()
        
        # Validation decision
        status = "ACCEPT" if kq_min <= KQ <= kq_max else "REJECT"
        
        validated_hotspots.append({
            'geometry': hotspot['geometry'],
            'hotspot_id': hotspot['hotspot_id'],
            'kq_score': KQ,
            'm_score': M,
            'validation_status': status,
            'species': 'buckwheat',
            'grid_cell_id': grid_id,
            'co2_alpha': env['co2_alpha'],
            'temperature_alpha': env['temperature_alpha'],
            'humidity_alpha': env['humidity_alpha'],
            'ndvi_alpha': env['ndvi_alpha'],
            'detection_confidence': hotspot['detection_confidence'],
            'area_km2': hotspot['area_km2']
        })
    
    # Statistics
    accepted = sum(1 for h in validated_hotspots if h['validation_status'] == 'ACCEPT')
    rejected = len(validated_hotspots) - accepted
    
    logger.info(f"✅ Validated {len(validated_hotspots)} hotspots")
    logger.info(f"   ACCEPTED: {accepted} ({accepted/len(validated_hotspots)*100:.1f}%)")
    logger.info(f"   REJECTED: {rejected} ({rejected/len(validated_hotspots)*100:.1f}%)")
    logger.info(f"   Mean KQ score: {np.mean([h['kq_score'] for h in validated_hotspots]):.3f}")
    logger.info(f"   Mean M score: {np.mean([h['m_score'] for h in validated_hotspots]):.3f}")
    
    return validated_hotspots

def step5_export_geojson(validated_hotspots):
    """Bước 5: Export final GeoJSON"""
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Exporting Final GeoJSON")
    logger.info("="*80)
    
    gdf = gpd.GeoDataFrame(validated_hotspots, crs='EPSG:4326')
    
    os.makedirs('outputs/geojson', exist_ok=True)
    output_path = 'outputs/geojson/hotspots.geojson'
    gdf.to_file(output_path, driver='GeoJSON')
    
    logger.info(f"✅ Exported: {output_path}")
    logger.info(f"   Total hotspots: {len(gdf)}")
    logger.info(f"   File size: {os.path.getsize(output_path)/1024:.2f} KB")
    
    return gdf

def step6_create_dummy_model():
    """Bước 6: Tạo dummy model.pt file"""
    logger.info("\n" + "="*80)
    logger.info("STEP 6: Creating Dummy model.pt (Demo)")
    logger.info("="*80)
    
    try:
        import torch
        import torch.nn as nn
        
        # Create simple dummy model
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(7, 64, 3, padding=1)
                self.conv2 = nn.Conv2d(64, 1, 1)
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.conv2(x)
                return x
        
        model = DummyModel()
        
        os.makedirs('models/pretrained', exist_ok=True)
        torch.save(model.state_dict(), 'models/pretrained/model.pt')
        
        size = os.path.getsize('models/pretrained/model.pt') / (1024**2)
        logger.info(f"✅ Created: models/pretrained/model.pt")
        logger.info(f"   Size: {size:.2f} MB")
        logger.info(f"   Note: This is a demo model. For production, train with real data.")
        
    except ImportError:
        logger.warning("⚠️  PyTorch not installed. Skipping model.pt creation.")
        logger.info("   For real deployment, install PyTorch and train Model 1.")

def print_summary(gdf):
    """Print final summary"""
    logger.info("\n" + "="*80)
    logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    
    logger.info("\n📦 FINAL OUTPUTS:")
    logger.info("   1. models/pretrained/model.pt")
    logger.info("      - PyTorch model (U-Net for hotspot detection)")
    logger.info("   ")
    logger.info("   2. outputs/geojson/hotspots.geojson")
    logger.info(f"      - {len(gdf)} validated hotspots")
    logger.info(f"      - {(gdf['validation_status']=='ACCEPT').sum()} ACCEPTED")
    logger.info(f"      - {(gdf['validation_status']=='REJECT').sum()} REJECTED")
    
    logger.info("\n📊 STATISTICS:")
    accepted = gdf[gdf['validation_status'] == 'ACCEPT']
    if len(accepted) > 0:
        logger.info(f"   Accepted Hotspots:")
        logger.info(f"     - Mean KQ score: {accepted['kq_score'].mean():.3f}")
        logger.info(f"     - Mean M score: {accepted['m_score'].mean():.3f}")
        logger.info(f"     - Mean temperature: {accepted['temperature_alpha'].mean():.1f}°C")
        logger.info(f"     - Mean NDVI: {accepted['ndvi_alpha'].mean():.2f}")
    
    logger.info("\n🗺️  NEXT STEPS:")
    logger.info("   1. Visualize in QGIS:")
    logger.info("      - Open QGIS → Add Vector Layer → outputs/geojson/hotspots.geojson")
    logger.info("   ")
    logger.info("   2. Or use online viewer:")
    logger.info("      - Upload to: https://geojson.io")
    logger.info("   ")
    logger.info("   3. For production deployment:")
    logger.info("      - Collect real Sentinel-2 data from Google Earth Engine")
    logger.info("      - Download real environmental data from NASA GES DISC")
    logger.info("      - Train Model 1 with labeled data (4-8 hours)")
    logger.info("      - Run full pipeline: python scripts/run_complete_pipeline.py")
    
    logger.info("\n" + "="*80)

def main():
    """Run complete demo pipeline"""
    logger.info("\n")
    logger.info("█" * 80)
    logger.info("  🌸 FLOWER BLOOM HOTSPOT DETECTION - DEMO PIPELINE")
    logger.info("█" * 80)
    logger.info("")
    logger.info("  Credentials:")
    logger.info(f"    NASA Earthdata: {os.environ['EARTHDATA_USERNAME']}")
    logger.info(f"    GEE Project: {os.environ['EE_PROJECT_ID']}")
    logger.info("")
    logger.info("  Region: Ha Giang, Vietnam (104.5-106.0°E, 22.0-23.5°N)")
    logger.info("  Species: Buckwheat (Tam Giác Mạch)")
    logger.info("  Mode: DEMO (using synthetic data)")
    logger.info("")
    logger.info("█" * 80)
    
    try:
        # Step 1: Grid
        grid_gdf = step1_create_grid()
        
        # Step 2: Environmental data
        env_data = step2_create_synthetic_env_data(grid_gdf)
        
        # Step 3: Model 1 detection
        hotspots = step3_simulate_model1_detection(grid_gdf)
        
        # Step 4: Model 2 validation
        validated = step4_model2_validation(hotspots, env_data, grid_gdf)
        
        # Step 5: Export GeoJSON
        gdf = step5_export_geojson(validated)
        
        # Step 6: Create dummy model
        step6_create_dummy_model()
        
        # Summary
        print_summary(gdf)
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
