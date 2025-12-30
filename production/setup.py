"""
Setup script for Flower Bloom Hotspot Prediction
Automates the setup process for production deployment
"""

import os
import sys
import shutil
import urllib.request
from pathlib import Path

def setup_production():
    """Setup production environment"""
    
    print("="*80)
    print("🌸 FLOWER BLOOM HOTSPOT PREDICTION - SETUP")
    print("="*80)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Create directories
    print("\n📁 Creating directories...")
    dirs = ['models', 'data', 'outputs', 'src']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"   ✅ {dir_name}/")
    
    # Check required files
    print("\n📂 Checking required files...")
    required_files = {
        'models/model.pt': 'AI model file',
        'data/master_grid.geojson': 'Geographic grid',
        'data/unified_dataset.parquet': 'Environmental data',
        'data/ha_giang_small_test_7ch.tif': 'Satellite image'
    }
    
    missing_files = []
    for file_path, description in required_files.items():
        if Path(file_path).exists():
            size = Path(file_path).stat().st_size / (1024**2)
            print(f"   ✅ {file_path} ({size:.1f} MB)")
        else:
            print(f"   ❌ {file_path} - {description}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing {len(missing_files)} required files!")
        print("   Please copy these files from the development environment:")
        for file_path in missing_files:
            print(f"     - {file_path}")
        return False
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    try:
        import subprocess
        result = subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("   ✅ Dependencies installed")
        else:
            print(f"   ⚠️  Warning: {result.stderr}")
    except Exception as e:
        print(f"   ⚠️  Could not install dependencies: {e}")
    
    # Test imports
    print("\n🧪 Testing imports...")
    test_imports = ['torch', 'numpy', 'pandas', 'geopandas', 'rasterio', 'yaml']
    
    for module in test_imports:
        try:
            __import__(module)
            print(f"   ✅ {module}")
        except ImportError:
            print(f"   ❌ {module} - not installed")
    
    # Test prediction
    print("\n🔬 Testing prediction system...")
    try:
        # Quick test without full prediction
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"   ✅ PyTorch device: {device}")
        
        import geopandas as gpd
        grid = gpd.read_file('data/master_grid.geojson')
        print(f"   ✅ Grid loaded: {len(grid)} cells")
        
        import pandas as pd
        env_data = pd.read_parquet('data/unified_dataset.parquet')
        print(f"   ✅ Environmental data: {len(env_data)} records")
        
    except Exception as e:
        print(f"   ⚠️  Test failed: {e}")
    
    print("\n" + "="*80)
    print("✅ SETUP COMPLETED!")
    print("="*80)
    
    print("\n🚀 READY TO USE:")
    print("   python predict.py --interactive")
    print("   python predict.py --flower buckwheat")
    
    return True

def create_sample_data():
    """Create sample data for testing"""
    
    print("\n🎨 Creating sample data...")
    
    try:
        import numpy as np
        import pandas as pd
        import geopandas as gpd
        from shapely.geometry import Polygon
        
        # Create sample grid
        grid_cells = []
        for i in range(15):
            for j in range(15):
                lon = 104.5 + j * 0.1
                lat = 22.0 + i * 0.1
                
                poly = Polygon([
                    (lon, lat),
                    (lon + 0.1, lat),
                    (lon + 0.1, lat + 0.1),
                    (lon, lat + 0.1)
                ])
                
                grid_cells.append({
                    'geometry': poly,
                    'grid_cell_id': f"grid_{i}_{j}"
                })
        
        grid_gdf = gpd.GeoDataFrame(grid_cells, crs='EPSG:4326')
        grid_gdf.to_file('data/master_grid.geojson', driver='GeoJSON')
        print("   ✅ Sample grid created")
        
        # Create sample environmental data
        np.random.seed(42)
        env_data = []
        
        for cell in grid_cells:
            env_data.append({
                'grid_cell_id': cell['grid_cell_id'],
                'co2_alpha': np.random.normal(415, 5),
                'co2_epsilon': np.random.uniform(0.02, 0.08),
                'temperature_alpha': np.random.normal(20, 3),
                'temperature_epsilon': np.random.uniform(0.05, 0.15),
                'humidity_alpha': np.random.normal(70, 10),
                'humidity_epsilon': np.random.uniform(0.05, 0.12),
                'ndvi_alpha': np.random.uniform(0.4, 0.8),
                'ndvi_epsilon': np.random.uniform(0.05, 0.15)
            })
        
        env_df = pd.DataFrame(env_data)
        env_df.to_parquet('data/unified_dataset.parquet')
        print("   ✅ Sample environmental data created")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error creating sample data: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Setup Flower Prediction System')
    parser.add_argument('--create-sample', action='store_true', 
                       help='Create sample data for testing')
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_data()
    else:
        setup_production()
