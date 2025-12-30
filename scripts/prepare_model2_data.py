"""
Prepare Environmental Data for Model 2 Training
Load, preprocess, and create time-series data for environmental validator
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import argparse
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EnvironmentalDataPreparator:
    """
    Prepare environmental data for Model 2
    """
    
    def __init__(self, unified_dataset_path: str):
        """
        Args:
            unified_dataset_path: Path to unified_dataset.parquet
        """
        self.dataset_path = Path(unified_dataset_path)
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {unified_dataset_path}")
        
        # Load data
        logger.info(f"Loading dataset: {self.dataset_path}")
        self.df = pd.read_parquet(self.dataset_path)
        logger.info(f"Loaded {len(self.df)} records")
        logger.info(f"Columns: {list(self.df.columns)}")
    
    def validate_columns(self):
        """Check if required columns exist"""
        required_cols = [
            'grid_cell_id',
            'co2_alpha', 'co2_epsilon',
            'temperature_alpha', 'temperature_epsilon',
            'humidity_alpha', 'humidity_epsilon',
            'ndvi_alpha', 'ndvi_epsilon'
        ]
        
        missing = [col for col in required_cols if col not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        logger.info("✅ All required columns present")
    
    def create_synthetic_timeseries(
        self,
        grid_cell_id: str,
        num_timesteps: int = 30,
        noise_level: float = 0.1
    ) -> pd.DataFrame:
        """
        Create synthetic time-series from alpha/epsilon values
        
        Args:
            grid_cell_id: Grid cell ID
            num_timesteps: Number of time steps to generate
            noise_level: Random noise level (0-1)
            
        Returns:
            DataFrame with columns: timestamp, median_co2, median_temperature, etc.
        """
        # Get alpha and epsilon values for this grid cell
        cell_data = self.df[self.df['grid_cell_id'] == grid_cell_id].iloc[0]
        
        # Generate timestamps (monthly data for ~2.5 years)
        timestamps = pd.date_range('2022-01-01', periods=num_timesteps, freq='M')
        
        timeseries_data = []
        
        for timestamp in timestamps:
            record = {'grid_cell_id': grid_cell_id, 'timestamp': timestamp}
            
            # Generate values for each variable
            for var in ['co2', 'temperature', 'humidity', 'ndvi']:
                alpha = cell_data[f'{var}_alpha']
                epsilon = cell_data[f'{var}_epsilon']
                
                # Generate value: alpha ± random * epsilon
                noise = np.random.uniform(-1, 1) * epsilon * noise_level
                value = alpha + noise
                
                record[f'median_{var}'] = value
            
            timeseries_data.append(record)
        
        return pd.DataFrame(timeseries_data)
    
    def create_full_timeseries_dataset(
        self,
        num_timesteps: int = 30,
        noise_level: float = 0.1,
        output_path: str = "data/processed/environmental_timeseries.parquet"
    ):
        """
        Create full time-series dataset for all grid cells
        
        Args:
            num_timesteps: Number of time steps per grid cell
            noise_level: Random noise level
            output_path: Where to save the output
        """
        logger.info(f"Generating time-series for {len(self.df)} grid cells...")
        
        all_timeseries = []
        
        for idx, row in self.df.iterrows():
            grid_id = row['grid_cell_id']
            
            # Create time-series for this grid cell
            ts = self.create_synthetic_timeseries(
                grid_cell_id=grid_id,
                num_timesteps=num_timesteps,
                noise_level=noise_level
            )
            
            all_timeseries.append(ts)
        
        # Combine all
        full_df = pd.concat(all_timeseries, ignore_index=True)
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(output_path, index=False)
        
        logger.info(f"✅ Time-series dataset saved: {output_path}")
        logger.info(f"   Total records: {len(full_df)}")
        logger.info(f"   Grid cells: {full_df['grid_cell_id'].nunique()}")
        logger.info(f"   Time steps per cell: {num_timesteps}")
        
        # Show sample
        logger.info("\nSample data:")
        print(full_df.head(10))
        
        return full_df
    
    def create_labels_from_model1_predictions(
        self,
        model1_predictions_geojson: str,
        output_csv: str = "data/processed/model2_labels.csv"
    ):
        """
        Create training labels for Model 2 from Model 1 predictions
        
        Args:
            model1_predictions_geojson: GeoJSON with Model 1 predictions
            output_csv: Output CSV file
        """
        import geopandas as gpd
        
        # Load Model 1 predictions
        gdf = gpd.read_file(model1_predictions_geojson)
        
        logger.info(f"Loaded {len(gdf)} predictions from Model 1")
        
        # Extract labels
        labels = []
        for idx, row in gdf.iterrows():
            labels.append({
                'grid_cell_id': row['grid_cell_id'],
                'model1_score': row.get('confidence', 1.0),
                'has_hotspot': 1 if row.get('hotspot_detected', False) else 0
            })
        
        labels_df = pd.DataFrame(labels)
        labels_df.to_csv(output_csv, index=False)
        
        logger.info(f"✅ Labels saved: {output_csv}")
        logger.info(f"   Positive samples: {labels_df['has_hotspot'].sum()}")
        logger.info(f"   Negative samples: {(1 - labels_df['has_hotspot']).sum()}")
        
        return labels_df


def main():
    parser = argparse.ArgumentParser(description="Prepare environmental data for Model 2")
    parser.add_argument('--input', type=str, 
                        default='data/processed/unified_dataset.parquet',
                        help='Path to unified dataset')
    parser.add_argument('--output', type=str,
                        default='data/processed/environmental_timeseries.parquet',
                        help='Output time-series dataset')
    parser.add_argument('--timesteps', type=int, default=30,
                        help='Number of time steps per grid cell')
    parser.add_argument('--noise', type=float, default=0.1,
                        help='Noise level (0-1)')
    
    args = parser.parse_args()
    
    # Initialize preparator
    preparator = EnvironmentalDataPreparator(args.input)
    
    # Validate columns
    preparator.validate_columns()
    
    # Create time-series dataset
    preparator.create_full_timeseries_dataset(
        num_timesteps=args.timesteps,
        noise_level=args.noise,
        output_path=args.output
    )
    
    logger.info("\n✅ Environmental data preparation completed!")
    logger.info(f"\n📝 NEXT: Test Model 2 validation")
    logger.info(f"   python src/models/model2_validator.py \\")
    logger.info(f"       --species-config configs/species/buckwheat.yaml \\")
    logger.info(f"       --env-data {args.output} \\")
    logger.info(f"       --grid-id grid_0_0")


if __name__ == "__main__":
    main()
