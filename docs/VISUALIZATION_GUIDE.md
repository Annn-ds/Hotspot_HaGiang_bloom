# 🗺️ Interactive Map Visualization Guide

Hệ thống visualization sử dụng **Folium** (Python wrapper cho Leaflet.js) để tạo bản đồ tương tác HTML.

---

## 🎯 Features

### ✅ Core Features
- **Interactive Pan & Zoom**: Di chuyển và zoom bản đồ
- **Multiple Base Layers**: OpenStreetMap, Satellite, Terrain, CartoDB
- **Layer Control**: Bật/tắt các layer
- **Tooltips & Popups**: Hiển thị thông tin chi tiết
- **Heatmap Overlay**: Hiển thị mật độ hotspots
- **Grid Overlay**: Hiển thị grid cells
- **Legend**: Chú thích màu sắc
- **Measurement Tools**: Đo khoảng cách và diện tích
- **Mouse Position**: Hiển thị tọa độ con trỏ
- **Fullscreen Mode**: Chế độ toàn màn hình
- **MiniMap**: Bản đồ thu nhỏ

### 🎨 Advanced Features
- **Satellite Imagery**: ESRI World Imagery
- **Side-by-Side Comparison**: So sánh before/after
- **Temporal Animation**: Hiển thị thay đổi theo thời gian
- **Custom Styling**: Tùy chỉnh màu sắc theo decision, KQ score, confidence

---

## 🚀 Quick Start

### **Option 1: Basic Visualization**

```powershell
# Visualize hotspots only
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson
```

### **Option 2: With Grid Overlay**

```powershell
# Add grid cells overlay
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --grid data/grid/master_grid.geojson
```

### **Option 3: Satellite Imagery**

```powershell
# Use satellite base layer
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --grid data/grid/master_grid.geojson `
    --satellite
```

---

## 📊 Output

**Generated File**: `outputs/visualizations/hotspot_map.html`

**Features in HTML:**
- 📱 Fully responsive (works on mobile)
- 🌐 No internet required after generation (standalone HTML)
- 🎨 Interactive legend and controls
- 📏 Measurement tools (distance, area)
- 🔍 Search and filter capabilities

**File Size**: ~500KB - 2MB (depending on number of hotspots)

---

## 🎨 Color Coding

### Decision-Based Coloring (Default)
```
🟢 Green (#2ecc71)  = ACCEPT (validated hotspots)
🔴 Red (#e74c3c)    = REJECT (failed validation)
⚫ Gray (#95a5a6)   = REJECT (low opacity, dashed)
```

### KQ Score-Based Coloring
```
🟢 Green (#2ecc71)  = KQ ≥ 85 (excellent)
🟠 Orange (#f39c12) = 82 ≤ KQ < 85 (good)
🔴 Red (#e74c3c)    = KQ < 82 (poor)
```

### Confidence-Based Coloring
```
🟢 Green (#2ecc71)  = Confidence ≥ 0.8 (high)
🟠 Orange (#f39c12) = 0.5 ≤ Confidence < 0.8 (medium)
🔴 Red (#e74c3c)    = Confidence < 0.5 (low)
```

---

## 🛠️ Advanced Usage

### Custom Map Center & Zoom

```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --center-lat 23.15 `
    --center-lon 105.075 `
    --zoom 12
```

### Disable Heatmap

```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --no-heatmap
```

### Custom Output Location

```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --output my_results/map.html
```

### Don't Auto-Open Browser

```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --no-open
```

---

## 🌍 Available Base Maps

### 1. **OpenStreetMap** (Default)
- Best for: General purpose, street-level detail
- Provider: OpenStreetMap contributors
- Free: ✅

### 2. **Satellite (ESRI World Imagery)**
- Best for: Vegetation analysis, terrain visualization
- Provider: ESRI, DigitalGlobe, GeoEye
- Free: ✅
- Use: `--satellite` flag

### 3. **Terrain (ESRI Topographic)**
- Best for: Elevation, landforms
- Provider: ESRI
- Free: ✅

### 4. **CartoDB Positron**
- Best for: Clean, minimal style
- Provider: CartoDB
- Free: ✅

### 5. **CartoDB Dark Matter**
- Best for: Dark theme, heatmap visualization
- Provider: CartoDB
- Free: ✅

### 6. **Stamen Terrain**
- Best for: Artistic terrain representation
- Provider: Stamen Design
- Free: ✅

---

## 📝 Programmatic Usage

### Python Script

```python
from src.visualization.leaflet_map import HotspotMapVisualizer

# Create visualizer
visualizer = HotspotMapVisualizer(
    center=(23.15, 105.075),  # Ha Giang coordinates
    zoom_start=10,
    tiles='OpenStreetMap'
)

# Visualize hotspots
visualizer.visualize_hotspots(
    hotspots_geojson='outputs/geojson/hotspots.geojson',
    grid_geojson='data/grid/master_grid.geojson',
    output_html='outputs/visualizations/my_map.html',
    show_grid=True,
    show_heatmap=True,
    auto_open=True
)
```

### Advanced: Custom Styling

```python
from src.visualization.advanced_map import AdvancedMapVisualizer

visualizer = AdvancedMapVisualizer(
    center=(23.15, 105.075),
    zoom_start=10
)

# Create map with multiple base layers
m = visualizer.create_multi_layer_map()

# Add custom layers
# ... (your custom code)

# Save
m.save('outputs/visualizations/custom_map.html')
```

---

## 🔍 Interactive Features

### Tooltips (Hover)
Hiển thị khi hover chuột:
- Grid Cell ID
- Decision (ACCEPT/REJECT)
- KQ Score
- Confidence
- M (Instability)

### Popups (Click)
Hiển thị khi click:
- Tất cả thông tin chi tiết
- Alpha values (CO₂, temp, humidity, NDVI)
- Epsilon values
- Thresholds
- Reason for rejection

### Layer Control
Bật/tắt layers:
- ✅ Grid Cells
- ✅ Hotspots (Accepted)
- ✅ Hotspots (Rejected) - hidden by default
- ✅ Heatmap
- ✅ Base Maps (switch between OSM, Satellite, etc.)

---

## 📊 Comparison & Animation

### Side-by-Side Comparison

```python
from src.visualization.advanced_map import AdvancedMapVisualizer

visualizer = AdvancedMapVisualizer()

visualizer.create_comparison_map(
    hotspots_before='outputs/geojson/model1_output.geojson',
    hotspots_after='outputs/geojson/model2_validated.geojson',
    output_html='outputs/visualizations/comparison.html'
)
```

### Temporal Animation

```python
visualizer.create_temporal_animation(
    geojson_files=[
        'outputs/2024-10.geojson',
        'outputs/2024-11.geojson',
        'outputs/2024-12.geojson'
    ],
    timestamps=['2024-10-01', '2024-11-01', '2024-12-01'],
    output_html='outputs/visualizations/animation.html'
)
```

---

## 🎯 Use Cases

### 1. **Quick Results Check**
```powershell
python scripts/visualize_hotspots.py --hotspots outputs/geojson/hotspots.geojson
```

### 2. **Detailed Analysis with Satellite**
```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --grid data/grid/master_grid.geojson `
    --satellite
```

### 3. **Presentation Mode**
```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --no-grid `
    --no-heatmap `
    --zoom 12
```

### 4. **Batch Processing**
```powershell
# Generate maps for multiple results
foreach ($file in Get-ChildItem outputs/geojson/*.geojson) {
    python scripts/visualize_hotspots.py `
        --hotspots $file.FullName `
        --output "outputs/visualizations/$($file.BaseName)_map.html" `
        --no-open
}
```

---

## ⚡ Performance Tips

### Large Datasets (>1000 hotspots)
- Disable heatmap: `--no-heatmap`
- Simplify geometries before visualization
- Use MarkerCluster for point data

### Slow Loading
- Check file size of GeoJSON
- Reduce precision of coordinates
- Use simplified grid

### Browser Compatibility
- ✅ Chrome/Edge (recommended)
- ✅ Firefox
- ✅ Safari
- ⚠️ IE11 (limited support)

---

## 🐛 Troubleshooting

### Map doesn't display
```
Problem: Blank white page
Fix: Check JavaScript console for errors
     Ensure GeoJSON is valid
```

### Layers missing
```
Problem: Some layers don't show
Fix: Check layer control (top-right corner)
     Ensure GeoJSON files exist
```

### Coordinates wrong
```
Problem: Map shows wrong location
Fix: Check coordinate order (lat, lon) not (lon, lat)
     Verify CRS is WGS84 (EPSG:4326)
```

---

## 📚 Dependencies

```txt
folium>=0.14.0          # Leaflet wrapper
geopandas>=0.12.0       # Spatial data handling
pandas>=1.5.0           # Data manipulation
```

Install:
```powershell
pip install folium geopandas pandas
```

---

## 🎓 Examples

### Example 1: Ha Giang Buckwheat
```powershell
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/ha_giang_buckwheat.geojson `
    --grid data/grid/master_grid.geojson `
    --satellite `
    --center-lat 23.15 `
    --center-lon 105.075 `
    --zoom 11
```

### Example 2: Multiple Species
```powershell
# Cherry Blossom
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/cherry_blossom.geojson `
    --output outputs/visualizations/cherry_map.html

# Lotus
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/lotus.geojson `
    --output outputs/visualizations/lotus_map.html
```

---

## 🌟 Best Practices

1. **Always use `--satellite`** for vegetation analysis
2. **Include grid** for spatial context
3. **Check tooltips** before sharing results
4. **Test on different zoom levels** (10-14 optimal)
5. **Export to PNG** if needed (browser screenshot)

---

## 📝 Summary

**TL;DR:**
```powershell
# Ultimate command
python scripts/visualize_hotspots.py `
    --hotspots outputs/geojson/hotspots.geojson `
    --grid data/grid/master_grid.geojson `
    --satellite
```

**No API key needed!** Folium uses free tile servers (OpenStreetMap, ESRI, etc.). 🎉
