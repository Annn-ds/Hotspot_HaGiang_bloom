# 🌸 Flower Bloom Hotspot Prediction - Production

## 🎯 Overview

Production-ready AI system for predicting flower bloom hotspots using satellite imagery and environmental data.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Prediction

```bash
# Interactive mode
python predict.py --interactive

# Command line mode
python predict.py --flower buckwheat --location "Hà Giang" --time "2024-10"

# Default (buckwheat in Hà Giang)
python predict.py
```

## 📊 Supported Species

| Species | Config File | Optimal Season | Key Factor |
|---------|-------------|----------------|------------|
| **Buckwheat** | `buckwheat.yaml` | Oct-Nov | Temperature (40%) |
| **Lotus** | `lotus.yaml` | Jun-Aug | Humidity (40%) |
| **Cherry Blossom** | `cherry_blossom.yaml` | Mar-Apr | Temperature (35%) |

## 📁 File Structure

```
production/
├── predict.py              # Main prediction script
├── requirements.txt        # Dependencies
├── README.md              # This file
├── models/
│   └── model.pt           # AI model (93MB)
├── configs/
│   ├── buckwheat.yaml     # Buckwheat species config
│   ├── lotus.yaml         # Lotus species config
│   └── cherry_blossom.yaml # Cherry blossom config
├── data/
│   ├── master_grid.geojson        # Geographic grid
│   ├── unified_dataset.parquet    # Environmental data
│   └── ha_giang_small_test_7ch.tif # Satellite image
├── src/                   # Source code modules
└── outputs/               # Prediction results
```

## 🔧 Configuration

### Species Configuration

Edit `configs/{species}.yaml` to customize:

```yaml
weights:
  co2: 0.15          # CO2 importance (0-1)
  temperature: 0.40   # Temperature importance
  humidity: 0.25      # Humidity importance  
  ndvi: 0.20          # Vegetation importance

threshold:
  kq_min: 0.60       # Minimum quality score
  kq_max: 1.01       # Maximum quality score
```

### Model Settings

Edit `predict.py` Config class:

```python
class Config:
    DEVICE = 'cuda'  # or 'cpu'
    DETECTION_THRESHOLD = 0.5
    MIN_HOTSPOT_AREA = 100
```

## 📤 Output Format

Results saved as GeoJSON with properties:

```json
{
  "hotspot_id": "HS_0001",
  "kq_score": 0.742,
  "grid_cell_id": "grid_11_8", 
  "alpha_temperature": 22.7,
  "alpha_humidity": 84.4,
  "alpha_ndvi": 0.49,
  "species": "Buckwheat"
}
```

## 🗺️ Viewing Results

### QGIS
1. Open QGIS
2. Layer → Add Vector Layer
3. Select `outputs/hotspots_*.geojson`
4. Style by `kq_score`

### Online
- Upload to: https://geojson.io
- Or: https://kepler.gl

### Python
```python
import geopandas as gpd
gdf = gpd.read_file('outputs/hotspots_buckwheat_*.geojson')
gdf.plot(column='kq_score', cmap='YlOrRd', legend=True)
```

## 🔬 Technical Details

### Model Architecture
- **Model 1**: U-Net with 7-channel input (R,G,B,NIR,NDVI,EVI,SAVI)
- **Model 2**: Environmental validator with weighted scoring

### Data Sources
- **Satellite**: Sentinel-2 imagery (10m resolution)
- **Environmental**: CO₂, temperature, humidity, NDVI
- **Grid**: 0.1° × 0.1° geographic cells

### Algorithm
1. **Detection**: U-Net segments hotspot regions from satellite data
2. **Validation**: Environmental conditions filtered by species requirements
3. **Scoring**: KQ = weighted_sum(alphas) × (1 - instability)
4. **Output**: GeoJSON with validated hotspots

## 🚀 Performance

- **Processing Time**: 2-5 minutes (CPU), 30-60 seconds (GPU)
- **Memory Usage**: ~2GB RAM
- **Accuracy**: 75-85% validation rate
- **Coverage**: ~1.5% hotspot detection rate

## 🔧 Troubleshooting

### Common Issues

**"No module named torch"**
```bash
pip install torch torchvision
```

**"CUDA out of memory"**
```python
# Edit predict.py Config class
DEVICE = 'cpu'  # Force CPU usage
```

**"No hotspots found"**
- Try different species
- Adjust threshold in species config
- Check data availability

### Debug Mode

Add `--verbose` flag for detailed logging:
```bash
python predict.py --verbose
```

## 📞 Support

- **Issues**: Check error messages and logs
- **Performance**: Use GPU for faster processing
- **Accuracy**: Fine-tune species configs for your region

## 📄 License

MIT License - See LICENSE file for details.

---

**Production Version 1.0**  
**Last Updated**: October 2025  
**Compatible**: Python 3.8+, PyTorch 2.0+