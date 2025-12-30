"""
Visualize Hotspot Results
Easy-to-use script for creating interactive maps
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize flower hotspot detection results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic visualization
  python scripts/visualize_hotspots.py --hotspots outputs/geojson/hotspots.geojson

  # With grid overlay
  python scripts/visualize_hotspots.py \\
      --hotspots outputs/geojson/hotspots.geojson \\
      --grid data/grid/master_grid.geojson

  # Use satellite imagery
  python scripts/visualize_hotspots.py \\
      --hotspots outputs/geojson/hotspots.geojson \\
      --satellite

  # Custom output location
  python scripts/visualize_hotspots.py \\
      --hotspots outputs/geojson/hotspots.geojson \\
      --output my_custom_map.html
        """
    )
    
    parser.add_argument('--hotspots', type=str, required=True,
                        help='Path to hotspots GeoJSON file')
    parser.add_argument('--grid', type=str, default=None,
                        help='Path to grid GeoJSON file (optional)')
    parser.add_argument('--output', type=str,
                        default='outputs/visualizations/hotspot_map.html',
                        help='Output HTML file path')
    parser.add_argument('--satellite', action='store_true',
                        help='Use satellite imagery as base layer')
    parser.add_argument('--no-heatmap', action='store_true',
                        help='Disable heatmap overlay')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid layer even if provided')
    parser.add_argument('--no-open', action='store_true',
                        help='Do not automatically open in browser')
    parser.add_argument('--center-lat', type=float, default=None,
                        help='Custom map center latitude')
    parser.add_argument('--center-lon', type=float, default=None,
                        help='Custom map center longitude')
    parser.add_argument('--zoom', type=int, default=10,
                        help='Initial zoom level (default: 10)')
    
    args = parser.parse_args()
    
    # Check if hotspots file exists
    if not Path(args.hotspots).exists():
        logger.error(f"❌ Hotspots file not found: {args.hotspots}")
        logger.info("\n📝 Make sure you have run the pipeline first:")
        logger.info("   python run_pipeline.py ...")
        sys.exit(1)
    
    # Import visualization modules
    if args.satellite:
        logger.info("Using advanced visualization with satellite imagery...")
        from src.visualization.advanced_map import create_quick_visualization
        
        create_quick_visualization(
            hotspots_geojson=args.hotspots,
            grid_geojson=args.grid if not args.no_grid else None,
            output_html=args.output,
            use_satellite=True,
            auto_open=not args.no_open
        )
    else:
        logger.info("Using standard visualization with Leaflet...")
        from src.visualization.leaflet_map import HotspotMapVisualizer
        import geopandas as gpd
        
        # Determine center
        if args.center_lat and args.center_lon:
            center = (args.center_lat, args.center_lon)
        else:
            # Auto-detect from hotspots
            gdf = gpd.read_file(args.hotspots)
            centroid = gdf.unary_union.centroid
            center = (centroid.y, centroid.x)
            logger.info(f"Auto-detected map center: {center}")
        
        # Create visualizer
        visualizer = HotspotMapVisualizer(
            center=center,
            zoom_start=args.zoom,
            tiles='OpenStreetMap'
        )
        
        # Visualize
        visualizer.visualize_hotspots(
            hotspots_geojson=args.hotspots,
            grid_geojson=args.grid if not args.no_grid else None,
            output_html=args.output,
            show_grid=not args.no_grid,
            show_heatmap=not args.no_heatmap,
            auto_open=not args.no_open
        )
    
    logger.info("\n✅ Visualization completed!")
    logger.info(f"   Output: {args.output}")
    logger.info(f"\n💡 TIP: You can also open the HTML file directly in any browser")


if __name__ == "__main__":
    main()
