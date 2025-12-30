"""
Advanced Map Visualization with Multiple Tile Layers
Includes satellite imagery, terrain maps, and custom styling
"""

import folium
from folium import plugins
import geopandas as gpd
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedMapVisualizer:
    """
    Advanced map visualization with multiple base layers
    """
    
    # Available tile layers
    TILE_LAYERS = {
        'OpenStreetMap': {
            'tiles': 'OpenStreetMap',
            'name': 'OpenStreetMap',
            'attr': 'OpenStreetMap'
        },
        'Satellite': {
            'tiles': 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            'name': 'Satellite (ESRI)',
            'attr': 'Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community'
        },
        'Terrain': {
            'tiles': 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
            'name': 'Terrain (ESRI)',
            'attr': 'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community'
        },
        'CartoDB_Positron': {
            'tiles': 'CartoDB positron',
            'name': 'CartoDB Positron',
            'attr': 'CartoDB'
        },
        'CartoDB_Dark': {
            'tiles': 'CartoDB dark_matter',
            'name': 'CartoDB Dark',
            'attr': 'CartoDB'
        },
        'Stamen_Terrain': {
            'tiles': 'Stamen Terrain',
            'name': 'Stamen Terrain',
            'attr': 'Map tiles by Stamen Design'
        }
    }
    
    def __init__(
        self,
        center: tuple = (23.15, 105.075),
        zoom_start: int = 10
    ):
        """
        Initialize advanced visualizer
        
        Args:
            center: (latitude, longitude)
            zoom_start: Initial zoom level
        """
        self.center = center
        self.zoom_start = zoom_start
    
    def create_multi_layer_map(self) -> folium.Map:
        """
        Create map with multiple base layers
        
        Returns:
            Folium Map with multiple tile layers
        """
        # Start with OpenStreetMap
        m = folium.Map(
            location=self.center,
            zoom_start=self.zoom_start,
            tiles='OpenStreetMap',
            control_scale=True
        )
        
        # Add additional tile layers
        for layer_name, layer_info in self.TILE_LAYERS.items():
            if layer_name == 'OpenStreetMap':
                continue  # Already added as base
            
            folium.TileLayer(
                tiles=layer_info['tiles'],
                name=layer_info['name'],
                attr=layer_info['attr'],
                overlay=False,
                control=True
            ).add_to(m)
        
        # Add plugins
        plugins.Fullscreen().add_to(m)
        plugins.MousePosition().add_to(m)
        plugins.MeasureControl().add_to(m)
        
        # Add layer control (must be after all layers)
        folium.LayerControl(position='topright').add_to(m)
        
        # Add minimap
        minimap = plugins.MiniMap(
            toggle_display=True,
            tile_layer='OpenStreetMap',
            position='bottomright',
            width=150,
            height=150,
            zoom_level_offset=-5
        )
        m.add_child(minimap)
        
        return m
    
    def create_comparison_map(
        self,
        hotspots_before: str,
        hotspots_after: str,
        output_html: str = "outputs/visualizations/comparison_map.html"
    ):
        """
        Create side-by-side comparison map
        
        Args:
            hotspots_before: GeoJSON before validation
            hotspots_after: GeoJSON after validation
            output_html: Output HTML file
        """
        # Load data
        gdf_before = gpd.read_file(hotspots_before)
        gdf_after = gpd.read_file(hotspots_after)
        
        # Create dual map
        m = plugins.DualMap(
            location=self.center,
            zoom_start=self.zoom_start,
            tiles='OpenStreetMap'
        )
        
        # Add before (left map)
        folium.GeoJson(
            gdf_before,
            name='Before Validation',
            style_function=lambda x: {
                'fillColor': '#3498db',
                'color': '#2980b9',
                'weight': 2,
                'fillOpacity': 0.5
            }
        ).add_to(m.m1)
        
        # Add after (right map)
        folium.GeoJson(
            gdf_after,
            name='After Validation',
            style_function=lambda x: {
                'fillColor': '#2ecc71',
                'color': '#27ae60',
                'weight': 2,
                'fillOpacity': 0.5
            }
        ).add_to(m.m2)
        
        # Save
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        logger.info(f"✅ Comparison map saved: {output_path}")
        
        return m
    
    def create_temporal_animation(
        self,
        geojson_files: list,
        timestamps: list,
        output_html: str = "outputs/visualizations/temporal_animation.html"
    ):
        """
        Create animated map showing temporal changes
        
        Args:
            geojson_files: List of GeoJSON file paths
            timestamps: List of timestamp strings
            output_html: Output HTML file
        """
        m = self.create_multi_layer_map()
        
        # Create timestamped GeoJSON
        features = []
        
        for geojson_file, timestamp in zip(geojson_files, timestamps):
            gdf = gpd.read_file(geojson_file)
            
            for idx, row in gdf.iterrows():
                feature = {
                    'type': 'Feature',
                    'geometry': row['geometry'].__geo_interface__,
                    'properties': {
                        'time': timestamp,
                        'popup': f"Time: {timestamp}",
                        'style': {
                            'color': '#2ecc71',
                            'weight': 2
                        }
                    }
                }
                features.append(feature)
        
        # Add TimestampedGeoJson
        plugins.TimestampedGeoJson(
            {
                'type': 'FeatureCollection',
                'features': features
            },
            period='P1M',  # 1 month intervals
            add_last_point=True,
            auto_play=False,
            loop=True,
            max_speed=1,
            loop_button=True,
            date_options='YYYY-MM-DD',
            time_slider_drag_update=True
        ).add_to(m)
        
        # Save
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        logger.info(f"✅ Temporal animation saved: {output_path}")
        
        return m


def create_quick_visualization(
    hotspots_geojson: str,
    grid_geojson: Optional[str] = None,
    output_html: str = "outputs/visualizations/quick_map.html",
    use_satellite: bool = True,
    auto_open: bool = True
):
    """
    Quick visualization function for easy use
    
    Args:
        hotspots_geojson: Path to hotspots GeoJSON
        grid_geojson: Path to grid GeoJSON (optional)
        output_html: Output HTML file
        use_satellite: Use satellite base layer
        auto_open: Open in browser
    """
    from src.visualization.leaflet_map import HotspotMapVisualizer
    
    # Determine map center from hotspots
    gdf = gpd.read_file(hotspots_geojson)
    centroid = gdf.unary_union.centroid
    center = (centroid.y, centroid.x)
    
    # Create visualizer
    if use_satellite:
        visualizer = AdvancedMapVisualizer(center=center)
        m = visualizer.create_multi_layer_map()
        
        # Add hotspots manually
        folium.GeoJson(
            gdf,
            name='Hotspots',
            style_function=lambda x: {
                'fillColor': '#2ecc71' if x['properties'].get('decision') == 'ACCEPT' else '#e74c3c',
                'color': '#27ae60' if x['properties'].get('decision') == 'ACCEPT' else '#c0392b',
                'weight': 2,
                'fillOpacity': 0.6
            }
        ).add_to(m)
        
        if grid_geojson:
            grid_gdf = gpd.read_file(grid_geojson)
            folium.GeoJson(
                grid_gdf,
                name='Grid',
                style_function=lambda x: {
                    'fillColor': 'transparent',
                    'color': '#888888',
                    'weight': 1,
                    'opacity': 0.3
                }
            ).add_to(m)
    else:
        visualizer = HotspotMapVisualizer(center=center)
        m = visualizer.create_base_map()
        if grid_geojson:
            m = visualizer.add_grid_layer(m, grid_geojson)
        m = visualizer.add_hotspot_layer(m, hotspots_geojson)
        m = visualizer.add_legend(m)
    
    # Save
    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    
    logger.info(f"✅ Quick visualization saved: {output_path}")
    
    if auto_open:
        import webbrowser
        webbrowser.open(f'file://{output_path.absolute()}')
    
    return m


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Advanced map visualization")
    parser.add_argument('--hotspots', type=str, required=True,
                        help='Path to hotspots GeoJSON')
    parser.add_argument('--grid', type=str, default=None,
                        help='Path to grid GeoJSON')
    parser.add_argument('--output', type=str,
                        default='outputs/visualizations/advanced_map.html',
                        help='Output HTML file')
    parser.add_argument('--satellite', action='store_true',
                        help='Use satellite imagery')
    
    args = parser.parse_args()
    
    create_quick_visualization(
        hotspots_geojson=args.hotspots,
        grid_geojson=args.grid,
        output_html=args.output,
        use_satellite=args.satellite
    )
