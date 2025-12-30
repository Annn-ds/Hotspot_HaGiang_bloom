"""
🌸 FLOWER BLOOM HOTSPOT PREDICTION - PRODUCTION VERSION
Hệ thống dự đoán điểm nóng hoa nở cho production

Cách dùng:
    python predict.py
    
Hoặc:
    python predict.py --flower buckwheat --location "Hà Giang" --time "2024-10"
"""

import sys
import os
import torch
import numpy as np
import pandas as pd
import geopandas as gpd
import warnings
import yaml
import argparse
from pathlib import Path
from datetime import datetime
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("="*80)
print("🌸 FLOWER BLOOM HOTSPOT PREDICTION - PRODUCTION")
print("="*80)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

class Config:
    """Production configuration"""
    
    # Paths
    MODEL_PATH = "models/model.pt"
    GRID_PATH = "data/master_grid.geojson"
    ENV_DATA_PATH = "data/unified_dataset.parquet"
    SATELLITE_IMAGE_PATH = "data/ha_giang_small_test_7ch.tif"
    OUTPUT_DIR = "outputs"
    
    # Species configs
    SPECIES_CONFIGS = {
        'buckwheat': 'configs/buckwheat.yaml',
        'lotus': 'configs/lotus.yaml', 
        'cherry_blossom': 'configs/cherry_blossom.yaml'
    }
    
    # Model settings
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    TILE_SIZE = 256
    DETECTION_THRESHOLD = 0.5
    MIN_HOTSPOT_AREA = 100

# ==============================================================================
# MODEL CLASSES
# ==============================================================================

import segmentation_models_pytorch as smp

class UNetFlowerDetector(torch.nn.Module):
    """
    U-Net model cho phát hiện điểm nóng hoa nở
    Sử dụng segmentation_models_pytorch với encoder pretrained
    """
    
    def __init__(
        self,
        in_channels: int = 7,
        classes: int = 1,
        encoder_name: str = "resnet34",
        encoder_weights = "imagenet",
        activation = None
    ):
        """
        Args:
            in_channels: Số kênh đầu vào (VD: 7 cho [R,G,B,NIR,NDVI,EVI,SAVI])
            classes: Số lớp output (1 cho binary segmentation)
            encoder_name: Tên encoder backbone
            encoder_weights: Pretrained weights ('imagenet' hoặc None)
            activation: Activation function ('sigmoid', None)
        """
        super(UNetFlowerDetector, self).__init__()
        
        # Khởi tạo U-Net từ segmentation_models_pytorch
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation
        )
        
        # Lưu thông tin cấu hình
        self.in_channels = in_channels
        self.classes = classes
        self.encoder_name = encoder_name
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, classes, H, W]
        """
        return self.model(x)

# ==============================================================================
# PREDICTION PIPELINE
# ==============================================================================

class FlowerPredictionPipeline:
    """Production prediction pipeline"""
    
    def __init__(self):
        self.config = Config()
        self.model = None
        self.grid = None
        self.env_data = None
        
    def load_model(self):
        """Load Model 1"""
        print("\n🤖 Loading AI Model...")
        
        self.model = UNetFlowerDetector(
            in_channels=7,
            classes=1,
            encoder_name="resnet34",
            encoder_weights=None
        )
        
        try:
            state_dict = torch.load(self.config.MODEL_PATH, map_location=self.config.DEVICE)
            self.model.load_state_dict(state_dict)
            self.model.to(self.config.DEVICE)
            self.model.eval()
            print(f"   ✅ Model loaded on {self.config.DEVICE}")
        except Exception as e:
            print(f"   ❌ Error loading model: {e}")
            return False
            
        return True
    
    def load_data(self):
        """Load supporting data"""
        print("\n📂 Loading Data...")
        
        try:
            # Grid
            self.grid = gpd.read_file(self.config.GRID_PATH)
            print(f"   ✅ Grid: {len(self.grid)} cells")
            
            # Environmental data
            self.env_data = pd.read_parquet(self.config.ENV_DATA_PATH)
            print(f"   ✅ Environmental data: {len(self.env_data)} records")
            
            return True
        except Exception as e:
            print(f"   ❌ Error loading data: {e}")
            return False
    
    def detect_hotspots(self, image_path):
        """Model 1: Detect hotspots from satellite image"""
        print("\n🔍 Model 1: Hotspot Detection...")
        
        try:
            import rasterio
            
            # Load image
            with rasterio.open(image_path) as src:
                image_data = src.read()  # (7, H, W)
            
            # Prepare tensor
            image_tensor = torch.from_numpy(image_data).float()
            if image_tensor.max() > 1:
                image_tensor = image_tensor / 10000.0
            image_tensor = image_tensor.unsqueeze(0).to(self.config.DEVICE)
            
            # Inference
            with torch.no_grad():
                logits = self.model(image_tensor)
                probabilities = torch.sigmoid(logits)
                binary_mask = (probabilities > self.config.DETECTION_THRESHOLD).float()
            
            mask = binary_mask[0, 0].cpu().numpy()
            hotspot_pixels = (mask == 1).sum()
            
            print(f"   ✅ Detected: {hotspot_pixels:,} hotspot pixels")
            
            return mask
            
        except Exception as e:
            print(f"   ❌ Error in detection: {e}")
            return None
    
    def validate_hotspots(self, species_key, num_candidates=50):
        """Model 2: Validate hotspots with environmental conditions"""
        print(f"\n✅ Model 2: Environmental Validation ({species_key})...")
        
        try:
            # Load species config
            config_path = self.config.SPECIES_CONFIGS[species_key]
            with open(config_path, 'r', encoding='utf-8') as f:
                species_config = yaml.safe_load(f)
            
            weights = species_config['weights']
            threshold_min = species_config['threshold']['kq_min']
            threshold_max = species_config['threshold']['kq_max']
            
            # Sample candidate cells
            candidates = self.grid.sample(min(num_candidates, len(self.grid)))
            
            validated = []
            
            for _, cell in candidates.iterrows():
                grid_id = cell['grid_cell_id']
                
                # Get environmental data
                env_row = self.env_data[self.env_data['grid_cell_id'] == grid_id]
                if len(env_row) == 0:
                    continue
                
                env = env_row.iloc[0]
                
                # Calculate KQ score
                kq_score = self._calculate_kq_score(env, weights)
                
                # Decision
                if threshold_min <= kq_score <= threshold_max:
                    validated.append({
                        'geometry': cell.geometry,
                        'hotspot_id': f"HS_{len(validated)+1:04d}",
                        'grid_cell_id': grid_id,
                        'kq_score': kq_score,
                        'alpha_co2': env['co2_alpha'],
                        'alpha_temperature': env['temperature_alpha'],
                        'alpha_humidity': env['humidity_alpha'],
                        'alpha_ndvi': env['ndvi_alpha'],
                        'species': species_config['species_name']
                    })
            
            print(f"   ✅ Validated: {len(validated)} hotspots")
            
            return validated
            
        except Exception as e:
            print(f"   ❌ Error in validation: {e}")
            return []
    
    def _calculate_kq_score(self, env, weights):
        """Calculate KQ score from environmental data"""
        
        # Normalize alpha values
        norm_co2 = min(env['co2_alpha'] / 450.0, 1.0)
        norm_temp = min(env['temperature_alpha'] / 30.0, 1.0)
        norm_humidity = min(env['humidity_alpha'] / 100.0, 1.0)
        norm_ndvi = min(env['ndvi_alpha'], 1.0)
        
        # Weighted sum
        kq_base = (weights['co2'] * norm_co2 + 
                   weights['temperature'] * norm_temp + 
                   weights['humidity'] * norm_humidity + 
                   weights['ndvi'] * norm_ndvi)
        
        # Instability penalty
        instability = (env['co2_epsilon'] + env['temperature_epsilon'] + 
                      env['humidity_epsilon'] + env.get('ndvi_epsilon', 0.1)) / 4
        
        # Final score
        kq_score = kq_base * (1 - min(instability, 0.5))
        
        return kq_score
    
    def save_results(self, validated_hotspots, species_key, location, time_period):
        """Save results to GeoJSON"""
        print("\n💾 Saving Results...")
        
        if not validated_hotspots:
            print("   ⚠️  No hotspots to save")
            return None
        
        try:
            # Create GeoDataFrame
            gdf = gpd.GeoDataFrame(validated_hotspots, crs='EPSG:4326')
            
            # Generate filename
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"hotspots_{species_key}_{timestamp}.geojson"
            
            # Save
            output_dir = Path(self.config.OUTPUT_DIR)
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / filename
            
            gdf.to_file(output_path, driver='GeoJSON')
            
            print(f"   ✅ Saved: {output_path}")
            print(f"   📊 Records: {len(gdf)}")
            print(f"   📏 Size: {output_path.stat().st_size / 1024:.1f} KB")
            
            return output_path, gdf
            
        except Exception as e:
            print(f"   ❌ Error saving: {e}")
            return None, None
    
    def predict(self, species_key, location="Hà Giang", time_period="2024-10"):
        """Main prediction function"""
        
        print(f"\n🎯 PREDICTION REQUEST:")
        print(f"   Species: {species_key}")
        print(f"   Location: {location}")
        print(f"   Time: {time_period}")
        
        # Load model and data
        if not self.load_model():
            return None
        
        if not self.load_data():
            return None
        
        # Run detection
        mask = self.detect_hotspots(self.config.SATELLITE_IMAGE_PATH)
        if mask is None:
            return None
        
        # Run validation
        validated = self.validate_hotspots(species_key)
        
        # Save results
        output_path, gdf = self.save_results(validated, species_key, location, time_period)
        
        if gdf is not None:
            self._display_summary(gdf, output_path)
        
        return output_path, gdf
    
    def _display_summary(self, gdf, output_path):
        """Display prediction summary"""
        
        print("\n" + "="*80)
        print("🎉 PREDICTION COMPLETED")
        print("="*80)
        
        print(f"\n📊 RESULTS:")
        print(f"   Total hotspots: {len(gdf)}")
        print(f"   Mean KQ score: {gdf['kq_score'].mean():.3f}")
        print(f"   Max KQ score: {gdf['kq_score'].max():.3f}")
        
        if len(gdf) > 0:
            print(f"\n🏆 TOP 5 LOCATIONS:")
            top5 = gdf.nlargest(5, 'kq_score')
            
            for i, row in enumerate(top5.itertuples(), 1):
                print(f"   {i}. {row.hotspot_id}")
                print(f"      KQ Score: {row.kq_score:.3f}")
                print(f"      Temperature: {row.alpha_temperature:.1f}°C")
                print(f"      NDVI: {row.alpha_ndvi:.2f}")
        
        print(f"\n📄 OUTPUT:")
        print(f"   File: {output_path}")
        print(f"   Format: GeoJSON")
        print(f"   Usage: Import to QGIS or upload to geojson.io")

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    """Main function"""
    
    parser = argparse.ArgumentParser(description='Flower Bloom Hotspot Prediction')
    parser.add_argument('--flower', choices=['buckwheat', 'lotus', 'cherry_blossom'], 
                       default='buckwheat', help='Flower species')
    parser.add_argument('--location', default='Hà Giang, Việt Nam', help='Location')
    parser.add_argument('--time', default='2024-10', help='Time period')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    
    args = parser.parse_args()
    
    try:
        pipeline = FlowerPredictionPipeline()
        
        if args.interactive:
            # Interactive mode
            print("\n📝 INTERACTIVE MODE")
            print("Available species: buckwheat, lotus, cherry_blossom")
            species = input("Enter species: ").strip() or args.flower
            location = input("Enter location: ").strip() or args.location
            time_period = input("Enter time: ").strip() or args.time
        else:
            # Command line mode
            species = args.flower
            location = args.location
            time_period = args.time
        
        # Run prediction
        result = pipeline.predict(species, location, time_period)
        
        if result:
            print("\n✅ SUCCESS!")
            return 0
        else:
            print("\n❌ FAILED!")
            return 1
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
