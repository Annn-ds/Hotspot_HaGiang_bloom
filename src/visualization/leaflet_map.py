"""
Interactive Map Visualization with Leaflet
Visualize hotspot detection results on interactive maps
"""

import geopandas as gpd
import folium
from folium import plugins
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HotspotMapVisualizer:
    """
    Create interactive maps for hotspot visualization using Folium (Leaflet wrapper)
    """
    
    def __init__(
        self,
        center: Tuple[float, float] = (23.15, 105.075),  # Ha Giang coordinates
        zoom_start: int = 10,
        tiles: str = "OpenStreetMap"
    ):
        """
        Initialize map visualizer
        
        Args:
            center: (latitude, longitude) for map center
            zoom_start: Initial zoom level
            tiles: Base map tiles (OpenStreetMap, Stamen Terrain, CartoDB positron, etc.)
        """
        self.center = center
        self.zoom_start = zoom_start
        self.tiles = tiles
        
        logger.info(f"Initialized HotspotMapVisualizer at {center}, zoom={zoom_start}")
    
    def create_base_map(self) -> folium.Map:
        """
        Create base folium map
        
        Returns:
            Folium Map object
        """
        # Create map
        m = folium.Map(
            location=self.center,
            zoom_start=self.zoom_start,
            tiles=self.tiles,
            control_scale=True
        )
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        # Add fullscreen button
        plugins.Fullscreen(
            position='topright',
            title='Fullscreen',
            title_cancel='Exit fullscreen',
            force_separate_button=True
        ).add_to(m)
        
        # Add mouse position plugin
        plugins.MousePosition(
            position='bottomleft',
            separator=' | ',
            empty_string='NaN',
            lng_first=True,
            num_digits=6,
            prefix='Coordinates:'
        ).add_to(m)
        
        # Add measure control
        plugins.MeasureControl(
            position='topleft',
            primary_length_unit='kilometers',
            secondary_length_unit='meters',
            primary_area_unit='hectares',
            secondary_area_unit='sqmeters'
        ).add_to(m)
        
        return m
    
    def add_grid_layer(
        self,
        m: folium.Map,
        grid_geojson: str,
        layer_name: str = "Grid Cells",
        style: Optional[Dict] = None
    ) -> folium.Map:
        """
        Add grid cells to map
        
        Args:
            m: Folium map
            grid_geojson: Path to grid GeoJSON
            layer_name: Name for layer control
            style: Style dictionary for grid
            
        Returns:
            Updated map
        """
        if style is None:
            style = {
                'fillColor': 'transparent',
                'color': '#888888',
                'weight': 1,
                'opacity': 0.5
            }
        
        # Load grid
        grid_gdf = gpd.read_file(grid_geojson)
        logger.info(f"Loaded {len(grid_gdf)} grid cells")
        
        # Add to map
        folium.GeoJson(
            grid_gdf,
            name=layer_name,
            style_function=lambda x: style,
            tooltip=folium.GeoJsonTooltip(
                fields=['grid_cell_id'],
                aliases=['Grid ID:'],
                localize=True
            )
        ).add_to(m)
        
        return m
    
    def add_hotspot_layer(
        self,
        m: folium.Map,
        hotspots_geojson: str,
        layer_name: str = "Hotspots",
        color_by: str = 'decision',  # 'decision', 'KQ', 'confidence'
        show_heatmap: bool = True
    ) -> folium.Map:
        """
        Add hotspot detection results to map
        
        Args:
            m: Folium map
            hotspots_geojson: Path to hotspots GeoJSON
            layer_name: Name for layer control
            color_by: Field to color by
            show_heatmap: Show heatmap overlay
            
        Returns:
            Updated map
        """
        # Load hotspots
        hotspots_gdf = gpd.read_file(hotspots_geojson)
        logger.info(f"Loaded {len(hotspots_gdf)} hotspots")
        
        # Filter only accepted hotspots (if decision column exists)
        if 'decision' in hotspots_gdf.columns:
            accepted = hotspots_gdf[hotspots_gdf['decision'] == 'ACCEPT']
            rejected = hotspots_gdf[hotspots_gdf['decision'] == 'REJECT']
            logger.info(f"  Accepted: {len(accepted)}, Rejected: {len(rejected)}")
        else:
            accepted = hotspots_gdf
            rejected = gpd.GeoDataFrame()
        
        # Color mapping
        def get_color(feature):
            if color_by == 'decision':
                decision = feature['properties'].get('decision', 'UNKNOWN')
                return '#2ecc71' if decision == 'ACCEPT' else '#e74c3c'
            elif color_by == 'KQ':
                kq = feature['properties'].get('KQ', 0)
                # Green to red gradient
                if kq >= 85:
                    return '#2ecc71'
                elif kq >= 82:
                    return '#f39c12'
                else:
                    return '#e74c3c'
            elif color_by == 'confidence':
                conf = feature['properties'].get('confidence', 0)
                if conf >= 0.8:
                    return '#2ecc71'
                elif conf >= 0.5:
                    return '#f39c12'
                else:
                    return '#e74c3c'
            return '#3498db'
        
        # Add accepted hotspots
        if len(accepted) > 0:
            folium.GeoJson(
                accepted,
                name=f"{layer_name} (Accepted)",
                style_function=lambda x: {
                    'fillColor': get_color(x),
                    'color': get_color(x),
                    'weight': 2,
                    'fillOpacity': 0.6,
                    'opacity': 0.8
                },
                tooltip=self._create_tooltip(accepted),
                popup=self._create_popup(accepted)
            ).add_to(m)
        
        # Add rejected hotspots (different layer, default off)
        if len(rejected) > 0:
            rejected_layer = folium.GeoJson(
                rejected,
                name=f"{layer_name} (Rejected)",
                style_function=lambda x: {
                    'fillColor': '#95a5a6',
                    'color': '#7f8c8d',
                    'weight': 1,
                    'fillOpacity': 0.3,
                    'opacity': 0.5,
                    'dashArray': '5, 5'
                },
                tooltip=self._create_tooltip(rejected),
                show=False  # Hidden by default
            )
            rejected_layer.add_to(m)
        
        # Add heatmap for accepted hotspots
        if show_heatmap and len(accepted) > 0:
            heat_data = []
            for idx, row in accepted.iterrows():
                # Get centroid
                centroid = row.geometry.centroid
                lat, lon = centroid.y, centroid.x
                
                # Get intensity (use KQ or confidence)
                intensity = row.get('KQ', row.get('confidence', 1.0))
                if isinstance(intensity, (int, float)):
                    intensity = float(intensity) / 100.0  # Normalize
                else:
                    intensity = 1.0
                
                heat_data.append([lat, lon, intensity])
            
            plugins.HeatMap(
                heat_data,
                name='Heatmap',
                min_opacity=0.2,
                max_zoom=13,
                radius=15,
                blur=15,
                gradient={
                    0.0: 'blue',
                    0.5: 'lime',
                    0.8: 'yellow',
                    1.0: 'red'
                }
            ).add_to(m)
        
        return m
    
    def _create_tooltip(self, gdf: gpd.GeoDataFrame) -> folium.GeoJsonTooltip:
        """Create tooltip for features"""
        # Detect available fields
        available_fields = []
        aliases = []
        
        field_mapping = {
            'grid_cell_id': 'Grid ID',
            'decision': 'Decision',
            'KQ': 'KQ Score',
            'confidence': 'Confidence',
            'M': 'Instability (M)',
            'reason': 'Reason'
        }
        
        for field, alias in field_mapping.items():
            if field in gdf.columns:
                available_fields.append(field)
                aliases.append(alias)
        
        if not available_fields:
            available_fields = ['grid_cell_id']
            aliases = ['Grid ID']
        
        return folium.GeoJsonTooltip(
            fields=available_fields,
            aliases=aliases,
            localize=True,
            sticky=True
        )
    
    def _create_popup(self, gdf: gpd.GeoDataFrame) -> folium.GeoJsonPopup:
        """Create detailed popup for features"""
        # Get all available fields
        fields = [col for col in gdf.columns if col != 'geometry']
        aliases = [col.replace('_', ' ').title() for col in fields]
        
        return folium.GeoJsonPopup(
            fields=fields,
            aliases=aliases,
            localize=True,
            max_width=300
        )
    
    def add_legend(
        self,
        m: folium.Map,
        title: str = "Hotspot Status",
        categories: Optional[Dict[str, str]] = None
    ) -> folium.Map:
        """
        Add custom legend to map
        
        Args:
            m: Folium map
            title: Legend title
            categories: Dict of {label: color}
            
        Returns:
            Updated map
        """
        if categories is None:
            categories = {
                'Accepted': '#2ecc71',
                'Rejected': '#e74c3c',
                'Uncertain': '#f39c12'
            }
        
        # Create legend HTML
        legend_html = f'''
        <div style="position: fixed; 
                    bottom: 50px; right: 50px; width: 180px; height: auto; 
                    background-color: white; z-index:9999; font-size:14px;
                    border:2px solid grey; border-radius: 5px; padding: 10px">
        <p style="margin: 0 0 10px 0; font-weight: bold;">{title}</p>
        '''
        
        for label, color in categories.items():
            legend_html += f'''
            <p style="margin: 5px 0;">
                <span style="background-color: {color}; 
                            width: 20px; height: 20px; 
                            display: inline-block; 
                            border: 1px solid black; 
                            margin-right: 8px;
                            vertical-align: middle;">
                </span>
                {label}
            </p>
            '''
        
        legend_html += '</div>'
        
        m.get_root().html.add_child(folium.Element(legend_html))
        
        return m
    
    def visualize_hotspots(
        self,
        hotspots_geojson: str,
        grid_geojson: Optional[str] = None,
        output_html: str = "outputs/visualizations/hotspot_map.html",
        show_grid: bool = True,
        show_heatmap: bool = True,
        auto_open: bool = True
    ):
        """
        Create complete interactive map visualization
        
        Args:
            hotspots_geojson: Path to hotspots GeoJSON
            grid_geojson: Path to grid GeoJSON (optional)
            output_html: Output HTML file path
            show_grid: Show grid layer
            show_heatmap: Show heatmap overlay
            auto_open: Open in browser automatically
        """
        logger.info("Creating interactive hotspot map...")
        
        # Create base map
        m = self.create_base_map()
        
        # Add grid if provided
        if show_grid and grid_geojson and Path(grid_geojson).exists():
            m = self.add_grid_layer(m, grid_geojson)
        
        # Add hotspots
        m = self.add_hotspot_layer(
            m, 
            hotspots_geojson,
            show_heatmap=show_heatmap
        )
        
        # Add legend
        m = self.add_legend(m)
        
        # Add title
        title_html = '''
        <div style="position: fixed; 
                    top: 10px; left: 50px; width: 400px; height: 60px; 
                    background-color: white; z-index:9999; 
                    border:2px solid grey; border-radius: 5px; padding: 10px;
                    font-family: Arial, sans-serif;">
        <h3 style="margin: 0; color: #2c3e50;">🌸 Flower Hotspot Detection</h3>
        <p style="margin: 5px 0 0 0; font-size: 12px; color: #7f8c8d;">
            Model 1 (U-Net) + Model 2 (Environmental Validator)
        </p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        # Save map
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        
        logger.info(f"✅ Interactive map saved: {output_path}")
        logger.info(f"   File size: {output_path.stat().st_size / 1024:.1f} KB")
        
        # Open in browser
        if auto_open:
            import webbrowser
            webbrowser.open(f'file://{output_path.absolute()}')
            logger.info("🌐 Opening map in browser...")
        
        return m


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize hotspot detection results")
    parser.add_argument('--hotspots', type=str, required=True,
                        help='Path to hotspots GeoJSON')
    parser.add_argument('--grid', type=str, default=None,
                        help='Path to grid GeoJSON (optional)')
    parser.add_argument('--output', type=str, 
                        default='outputs/visualizations/hotspot_map.html',
                        help='Output HTML file')
    parser.add_argument('--center-lat', type=float, default=23.15,
                        help='Map center latitude')
    parser.add_argument('--center-lon', type=float, default=105.075,
                        help='Map center longitude')
    parser.add_argument('--zoom', type=int, default=10,
                        help='Initial zoom level')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid layer')
    parser.add_argument('--no-heatmap', action='store_true',
                        help='Hide heatmap overlay')
    parser.add_argument('--no-open', action='store_true',
                        help='Do not open in browser')
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = HotspotMapVisualizer(
        center=(args.center_lat, args.center_lon),
        zoom_start=args.zoom,
        tiles="OpenStreetMap"
    )
    
    # Visualize
    visualizer.visualize_hotspots(
        hotspots_geojson=args.hotspots,
        grid_geojson=args.grid,
        output_html=args.output,
        show_grid=not args.no_grid,
        show_heatmap=not args.no_heatmap,
        auto_open=not args.no_open
    )


if __name__ == "__main__":
    main()
