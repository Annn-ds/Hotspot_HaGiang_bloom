"""
Test and Evaluate Model 2 (Environmental Validator)
Run validation and analyze performance
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.model2_validator import EnvironmentalValidator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Model2Evaluator:
    """
    Evaluate Model 2 performance
    """
    
    def __init__(
        self,
        validator: EnvironmentalValidator,
        timeseries_data: pd.DataFrame
    ):
        """
        Args:
            validator: EnvironmentalValidator instance
            timeseries_data: Time-series environmental data
        """
        self.validator = validator
        self.timeseries_data = timeseries_data
        
    def run_validation(self, grid_cell_ids: list = None) -> pd.DataFrame:
        """
        Run validation on all or specific grid cells
        
        Args:
            grid_cell_ids: List of grid cell IDs (None = all)
            
        Returns:
            DataFrame with validation results
        """
        if grid_cell_ids is None:
            grid_cell_ids = self.timeseries_data['grid_cell_id'].unique().tolist()
        
        logger.info(f"Running validation on {len(grid_cell_ids)} grid cells...")
        
        results_df = self.validator.batch_validate(
            grid_cell_ids=grid_cell_ids,
            environmental_data=self.timeseries_data,
            show_progress=True
        )
        
        return results_df
    
    def analyze_score_distribution(self, results_df: pd.DataFrame):
        """
        Analyze KQ score distribution
        """
        logger.info("\n=== Score Distribution Analysis ===")
        
        kq_scores = results_df['KQ'].values
        
        logger.info(f"KQ Score Statistics:")
        logger.info(f"  Mean: {kq_scores.mean():.4f}")
        logger.info(f"  Std: {kq_scores.std():.4f}")
        logger.info(f"  Min: {kq_scores.min():.4f}")
        logger.info(f"  Max: {kq_scores.max():.4f}")
        logger.info(f"  Median: {np.median(kq_scores):.4f}")
        
        # Decision breakdown
        decisions = results_df['decision'].value_counts()
        logger.info(f"\nDecision Breakdown:")
        for decision, count in decisions.items():
            pct = count / len(results_df) * 100
            logger.info(f"  {decision}: {count} ({pct:.1f}%)")
        
        # Reason breakdown (for rejections)
        rejections = results_df[results_df['decision'] == 'REJECT']
        if len(rejections) > 0:
            logger.info(f"\nRejection Reasons:")
            reasons = rejections['reason'].value_counts()
            for reason, count in reasons.items():
                pct = count / len(rejections) * 100
                logger.info(f"  {reason}: {count} ({pct:.1f}%)")
    
    def plot_score_distribution(
        self,
        results_df: pd.DataFrame,
        output_path: str = "outputs/visualizations/model2_score_dist.png"
    ):
        """
        Plot KQ score distribution
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. KQ Score Histogram
        ax = axes[0, 0]
        kq_scores = results_df['KQ'].values
        ax.hist(kq_scores, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(kq_scores.mean(), color='red', linestyle='--', label=f'Mean: {kq_scores.mean():.2f}')
        
        # Threshold lines
        threshold_min = results_df['threshold_min'].iloc[0]
        threshold_max = results_df['threshold_max'].iloc[0]
        ax.axvline(threshold_min, color='green', linestyle='-', label=f'Min Threshold: {threshold_min}')
        ax.axvline(threshold_max, color='orange', linestyle='-', label=f'Max Threshold: {threshold_max}')
        
        ax.set_xlabel('KQ Score')
        ax.set_ylabel('Frequency')
        ax.set_title('KQ Score Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. M (Instability) Score Histogram
        ax = axes[0, 1]
        m_scores = results_df['M'].values
        ax.hist(m_scores, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        ax.axvline(m_scores.mean(), color='red', linestyle='--', label=f'Mean: {m_scores.mean():.4f}')
        ax.set_xlabel('M (Instability Score)')
        ax.set_ylabel('Frequency')
        ax.set_title('Instability Score Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Decision Pie Chart
        ax = axes[1, 0]
        decision_counts = results_df['decision'].value_counts()
        colors = ['lightgreen' if d == 'ACCEPT' else 'lightcoral' for d in decision_counts.index]
        ax.pie(decision_counts.values, labels=decision_counts.index, autopct='%1.1f%%',
               colors=colors, startangle=90)
        ax.set_title('Validation Decisions')
        
        # 4. KQ vs M Scatter
        ax = axes[1, 1]
        accepted = results_df[results_df['decision'] == 'ACCEPT']
        rejected = results_df[results_df['decision'] == 'REJECT']
        
        if len(accepted) > 0:
            ax.scatter(accepted['M'], accepted['KQ'], alpha=0.6, c='green', label='ACCEPT', s=30)
        if len(rejected) > 0:
            ax.scatter(rejected['M'], rejected['KQ'], alpha=0.6, c='red', label='REJECT', s=30)
        
        ax.axhline(threshold_min, color='green', linestyle='--', alpha=0.5)
        ax.axhline(threshold_max, color='orange', linestyle='--', alpha=0.5)
        ax.set_xlabel('M (Instability)')
        ax.set_ylabel('KQ Score')
        ax.set_title('KQ vs Instability Score')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"✅ Plot saved: {output_path}")
        
        plt.show()
    
    def export_results(
        self,
        results_df: pd.DataFrame,
        output_csv: str = "outputs/model2_validation_results.csv"
    ):
        """
        Export validation results to CSV
        """
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Select key columns
        export_cols = [
            'grid_cell_id', 'KQ', 'M', 'total_weight',
            'decision', 'reason', 'threshold_min', 'threshold_max'
        ]
        
        # Add alpha values if available
        if 'alpha_dict' in results_df.columns:
            # Extract alpha dict to separate columns
            for var in ['co2', 'temperature', 'humidity', 'ndvi']:
                results_df[f'alpha_{var}'] = results_df['alpha_dict'].apply(
                    lambda x: x.get(var, np.nan) if isinstance(x, dict) else np.nan
                )
                export_cols.append(f'alpha_{var}')
        
        # Export
        results_df[export_cols].to_csv(output_path, index=False)
        logger.info(f"✅ Results exported: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Test and evaluate Model 2")
    parser.add_argument('--species-config', type=str,
                        default='configs/species/buckwheat.yaml',
                        help='Species configuration YAML')
    parser.add_argument('--env-data', type=str,
                        default='data/processed/environmental_timeseries.parquet',
                        help='Environmental time-series data')
    parser.add_argument('--use-cv', action='store_true',
                        help='Use CV for epsilon calculation')
    parser.add_argument('--output-csv', type=str,
                        default='outputs/model2_validation_results.csv',
                        help='Output CSV file')
    parser.add_argument('--plot', action='store_true',
                        help='Generate plots')
    
    args = parser.parse_args()
    
    # Check if environmental data exists
    if not Path(args.env_data).exists():
        logger.error(f"❌ Environmental data not found: {args.env_data}")
        logger.info("\n📝 Run this first to prepare data:")
        logger.info("   python scripts/prepare_model2_data.py")
        sys.exit(1)
    
    # Load environmental data
    logger.info(f"Loading environmental data: {args.env_data}")
    timeseries_data = pd.read_parquet(args.env_data)
    logger.info(f"Loaded {len(timeseries_data)} time-series records")
    logger.info(f"Grid cells: {timeseries_data['grid_cell_id'].nunique()}")
    
    # Initialize validator
    logger.info(f"\nInitializing validator with species config: {args.species_config}")
    validator = EnvironmentalValidator(
        species_config_path=args.species_config,
        use_cv_epsilon=args.use_cv
    )
    
    # Initialize evaluator
    evaluator = Model2Evaluator(
        validator=validator,
        timeseries_data=timeseries_data
    )
    
    # Run validation
    results_df = evaluator.run_validation()
    
    # Analyze
    evaluator.analyze_score_distribution(results_df)
    
    # Export results
    evaluator.export_results(results_df, output_csv=args.output_csv)
    
    # Plot if requested
    if args.plot:
        evaluator.plot_score_distribution(results_df)
    
    logger.info("\n✅ Model 2 evaluation completed!")
    logger.info(f"\n📝 NEXT: Run full pipeline with both models")
    logger.info(f"   python run_pipeline.py \\")
    logger.info(f"       --model1 models/checkpoints/best.pt \\")
    logger.info(f"       --species-config {args.species_config} \\")
    logger.info(f"       --grid data/grid/master_grid.geojson \\")
    logger.info(f"       --env-data {args.env_data} \\")
    logger.info(f"       --image data/processed/training/raw_composites/ha_giang_small_test_7ch.tif \\")
    logger.info(f"       --output outputs/geojson/hotspots_validated.geojson")


if __name__ == "__main__":
    main()
