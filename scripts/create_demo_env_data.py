"""
Create Demo Environmental Data for Model 2 Testing
Tạo synthetic CO2, Temperature, Humidity data
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path

print("Creating demo environmental data...")

# Load grid
grid_path = "data/grid/master_grid.geojson"
if not Path(grid_path).exists():
    print(f"❌ Grid file not found: {grid_path}")
    print("   Run: python src/data/create_grid.py first")
    exit(1)

grid = gpd.read_file(grid_path)
print(f"✅ Loaded grid: {len(grid)} cells")

# Generate synthetic environmental data
np.random.seed(42)
records = []

for idx, cell in grid.iterrows():
    # Tạo data "realistic" cho Ha Giang region
    records.append({
        'grid_cell_id': cell['grid_cell_id'],
        
        # CO2 (ppm) - realistic range
        'co2_alpha': np.random.uniform(410, 420),
        'co2_epsilon': np.random.uniform(0.02, 0.06),
        
        # Temperature (°C) - Ha Giang climate
        'temperature_alpha': np.random.uniform(15, 25),
        'temperature_epsilon': np.random.uniform(0.08, 0.15),
        
        # Humidity (%) - High in Vietnam
        'humidity_alpha': np.random.uniform(65, 85),
        'humidity_epsilon': np.random.uniform(0.05, 0.12),
        
        # NDVI - Will be computed from image, this is backup
        'ndvi_alpha': np.random.uniform(0.4, 0.8),
        'ndvi_epsilon': np.random.uniform(0.05, 0.15)
    })

df = pd.DataFrame(records)

# Save
output_path = "data/processed/unified_dataset.parquet"
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(output_path, index=False)

print(f"✅ Demo environmental data saved: {output_path}")
print(f"   Grid cells: {len(df)}")
print(f"\nSample data:")
print(df.head())
print(f"\nStatistics:")
print(df.describe())

print("\n📝 Next: Run full inference pipeline")
print("   python run_pipeline.py \\")
print("     --model1 models/pretrained/model.pt \\")
print("     --species-config configs/species/buckwheat.yaml \\")
print("     --grid data/grid/master_grid.geojson \\")
print("     --env-data data/processed/unified_dataset.parquet \\")
print("     --image data/processed/training/raw_composites/ha_giang_small_test_7ch.tif \\")
print("     --output outputs/geojson/hotspots.geojson")
