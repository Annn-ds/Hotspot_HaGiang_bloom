"""
Master Execution Script - Complete Pipeline
Chạy toàn bộ pipeline từ A đến Z:
  1. Grid Creation
  2. Data Download (Sentinel-2 + Environmental)
  3. Training Model 1
  4. Environmental Data Processing
  5. Model 2 Validation
  6. Final GeoJSON Export
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import logging
import argparse
from pathlib import Path
from datetime import datetime
import yaml

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CompletePipeline:
    """
    Orchestrator cho toàn bộ pipeline
    """
    
    def __init__(self, config_path: str):
        """
        Args:
            config_path: Path to pipeline configuration YAML
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from: {config_path}")
        logger.info(f"Pipeline name: {self.config.get('pipeline_name', 'Unnamed')}")
    
    def step1_create_grid(self):
        """
        Bước 1: Tạo grid cells
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 1: Creating Grid Cells")
        logger.info("="*80)
        
        from src.data.create_grid import GridGenerator
        
        bounds = self.config['grid']['bounds']  # [lon_min, lat_min, lon_max, lat_max]
        cell_size = self.config['grid']['cell_size']
        output_path = self.config['grid']['output_path']
        
        generator = GridGenerator(cell_size_degrees=cell_size)
        gdf = generator.create_grid(bounds=bounds)
        gdf.to_file(output_path, driver='GeoJSON')
        
        logger.info(f"✅ Grid created: {len(gdf)} cells → {output_path}")
    
    def step2_download_sentinel2(self):
        """
        Bước 2: Download Sentinel-2 data từ GEE
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 2: Downloading Sentinel-2 Data (GEE)")
        logger.info("="*80)
        
        from src.data.gee_sentinel2_processor import GEESentinel2Processor, create_aoi_from_bounds
        
        gee_config = self.config['sentinel2']
        processor = GEESentinel2Processor(project_id=gee_config['gee_project_id'])
        
        for aoi_config in gee_config['aois']:
            aoi = create_aoi_from_bounds(*aoi_config['bbox'])
            
            output_path = Path(gee_config['output_dir']) / f"{aoi_config['name']}_7ch.tif"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            processor.export_7channel_geotiff(
                aoi=aoi,
                start_date=aoi_config['start_date'],
                end_date=aoi_config['end_date'],
                output_path=str(output_path),
                scale=gee_config['scale']
            )
            
            logger.info(f"✅ Downloaded: {output_path}")
    
    def step3_download_environmental(self):
        """
        Bước 3: Download environmental data từ NASA GES DISC
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 3: Downloading Environmental Data (NASA GES DISC)")
        logger.info("="*80)
        
        from src.data.gesdics_downloader import GESDISCDownloader
        
        env_config = self.config['environmental']
        downloader = GESDISCDownloader(
            username=os.environ.get('EARTHDATA_USERNAME'),
            password=os.environ.get('EARTHDATA_PASSWORD')
        )
        
        bbox = tuple(self.config['grid']['bounds'])
        date_range = env_config['date_range']
        
        # Download CO2
        co2_files = downloader.batch_download(
            dataset_key='co2',
            start_date=date_range['start'],
            end_date=date_range['end'],
            output_dir=os.path.join(env_config['output_dir'], 'co2'),
            bbox=bbox
        )
        
        # Download Temperature
        temp_files = downloader.batch_download(
            dataset_key='temperature',
            start_date=date_range['start'],
            end_date=date_range['end'],
            output_dir=os.path.join(env_config['output_dir'], 'temperature'),
            bbox=bbox
        )
        
        # Download Humidity/Soil Moisture
        humidity_files = downloader.batch_download(
            dataset_key='soil_moisture',
            start_date=date_range['start'],
            end_date=date_range['end'],
            output_dir=os.path.join(env_config['output_dir'], 'humidity'),
            bbox=bbox
        )
        
        logger.info(f"✅ Downloaded environmental data:")
        logger.info(f"  - CO2: {len(co2_files)} files")
        logger.info(f"  - Temperature: {len(temp_files)} files")
        logger.info(f"  - Humidity: {len(humidity_files)} files")
    
    def step4_prepare_training_data(self):
        """
        Bước 4: Chuẩn bị training data (tiling + pseudo-labeling)
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 4: Preparing Training Data")
        logger.info("="*80)
        
        # Run prepare_training_data.py
        os.system(f'python scripts/prepare_training_data.py --gee-project {self.config["sentinel2"]["gee_project_id"]}')
        
        # Run labeling_assistant.py
        os.system('python scripts/labeling_assistant.py --visualize')
        
        logger.info("✅ Training data prepared")
        logger.info("⚠️  MANUAL STEP REQUIRED:")
        logger.info("    Review and refine pseudo-labels in data/processed/training/masks/")
    
    def step5_train_model1(self):
        """
        Bước 5: Huấn luyện Model 1 (U-Net)
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 5: Training Model 1 (U-Net)")
        logger.info("="*80)
        
        # Run training script
        training_config = self.config['training']['model1_config']
        os.system(f'python scripts/train_model1.py --config {training_config} --device cuda')
        
        logger.info("✅ Model 1 training completed")
        logger.info(f"   Model saved: {self.config['training']['model1_output']}")
    
    def step6_process_environmental_for_model2(self):
        """
        Bước 6: Xử lý environmental data cho Model 2
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 6: Processing Environmental Data for Model 2")
        logger.info("="*80)
        
        from src.data.gesdics_downloader import EnvironmentalDataProcessor
        
        env_config = self.config['environmental']
        processor = EnvironmentalDataProcessor(
            grid_geojson_path=self.config['grid']['output_path']
        )
        
        # Aggregate data
        co2_dir = os.path.join(env_config['output_dir'], 'co2')
        temp_dir = os.path.join(env_config['output_dir'], 'temperature')
        humidity_dir = os.path.join(env_config['output_dir'], 'humidity')
        
        co2_files = list(Path(co2_dir).glob('*.nc4'))
        temp_files = list(Path(temp_dir).glob('*.nc4'))
        humidity_files = list(Path(humidity_dir).glob('*.nc4'))
        
        unified_df = processor.prepare_model2_input(
            co2_files=[str(f) for f in co2_files],
            temp_files=[str(f) for f in temp_files],
            humidity_files=[str(f) for f in humidity_files],
            output_parquet=env_config['unified_output']
        )
        
        logger.info(f"✅ Environmental data processed: {env_config['unified_output']}")
    
    def step7_run_inference_pipeline(self):
        """
        Bước 7: Chạy inference pipeline (Model 1 + Model 2)
        """
        logger.info("\n" + "="*80)
        logger.info("STEP 7: Running Inference Pipeline")
        logger.info("="*80)
        
        pipeline_config = self.config['inference']
        
        cmd = (
            f"python run_pipeline.py "
            f"--model1 {pipeline_config['model1_path']} "
            f"--species-config {pipeline_config['species_config']} "
            f"--grid {pipeline_config['grid_path']} "
            f"--env-data {pipeline_config['env_data_path']} "
            f"--image {pipeline_config['input_image']} "
            f"--output {pipeline_config['output_geojson']} "
            f"--device {pipeline_config.get('device', 'cuda')}"
        )
        
        os.system(cmd)
        
        logger.info(f"✅ Inference completed")
        logger.info(f"   Output: {pipeline_config['output_geojson']}")
    
    def run_complete_pipeline(self, start_step: int = 1, end_step: int = 7):
        """
        Chạy toàn bộ pipeline từ step start_step đến end_step
        
        Args:
            start_step: Starting step (1-7)
            end_step: Ending step (1-7)
        """
        steps = {
            1: self.step1_create_grid,
            2: self.step2_download_sentinel2,
            3: self.step3_download_environmental,
            4: self.step4_prepare_training_data,
            5: self.step5_train_model1,
            6: self.step6_process_environmental_for_model2,
            7: self.step7_run_inference_pipeline
        }
        
        logger.info("\n" + "="*80)
        logger.info("🚀 STARTING COMPLETE PIPELINE")
        logger.info(f"   Running steps {start_step} to {end_step}")
        logger.info("="*80 + "\n")
        
        start_time = datetime.now()
        
        for step_num in range(start_step, end_step + 1):
            if step_num in steps:
                try:
                    steps[step_num]()
                except Exception as e:
                    logger.error(f"❌ Step {step_num} failed: {e}")
                    logger.error(f"   Pipeline stopped at step {step_num}")
                    return False
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        logger.info("\n" + "="*80)
        logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"   Total duration: {duration}")
        logger.info(f"   Final outputs:")
        logger.info(f"     - Model: {self.config['training']['model1_output']}")
        logger.info(f"     - GeoJSON: {self.config['inference']['output_geojson']}")
        logger.info("="*80 + "\n")
        
        return True


def main():
    parser = argparse.ArgumentParser(description="Run complete pipeline from A to Z")
    parser.add_argument('--config', type=str, required=True,
                        help='Path to pipeline configuration YAML')
    parser.add_argument('--start-step', type=int, default=1,
                        help='Starting step (1-7, default 1)')
    parser.add_argument('--end-step', type=int, default=7,
                        help='Ending step (1-7, default 7)')
    
    args = parser.parse_args()
    
    # Validate steps
    if not (1 <= args.start_step <= 7 and 1 <= args.end_step <= 7):
        logger.error("Steps must be in range 1-7")
        sys.exit(1)
    
    if args.start_step > args.end_step:
        logger.error("start-step must be <= end-step")
        sys.exit(1)
    
    # Run pipeline
    pipeline = CompletePipeline(config_path=args.config)
    success = pipeline.run_complete_pipeline(
        start_step=args.start_step,
        end_step=args.end_step
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
