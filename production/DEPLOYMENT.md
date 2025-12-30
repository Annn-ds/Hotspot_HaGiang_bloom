# 🚀 Deployment Guide

## 📦 Production Package Contents

```
production/                    # 108 MB total
├── predict.py                # Main application (15 KB)
├── requirements.txt          # Dependencies list (1 KB)
├── setup.py                 # Setup automation (4 KB)
├── README.md                # User documentation (8 KB)
├── DEPLOYMENT.md            # This file (3 KB)
├── models/
│   └── model.pt            # AI model (93.4 MB) ⭐
├── configs/
│   ├── buckwheat.yaml      # Buckwheat species (1 KB)
│   ├── lotus.yaml          # Lotus species (1 KB)
│   └── cherry_blossom.yaml # Cherry blossom species (1 KB)
├── data/
│   ├── master_grid.geojson         # Geographic grid (56 KB)
│   ├── unified_dataset.parquet     # Environmental data (23 KB)
│   └── ha_giang_small_test_7ch.tif # Satellite image (14.4 MB) ⭐
├── src/                    # Source modules (empty - self-contained)
└── outputs/                # Results folder (empty)
```

## 🎯 Deployment Options

### Option 1: Local Machine

```bash
# 1. Copy production folder to target machine
scp -r production/ user@server:/path/to/deployment/

# 2. Setup environment
cd /path/to/deployment/production/
python setup.py

# 3. Run prediction
python predict.py --flower buckwheat
```

### Option 2: Docker Container

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY production/ .

RUN pip install -r requirements.txt
RUN python setup.py

EXPOSE 5000
CMD ["python", "predict.py", "--interactive"]
```

```bash
# Build and run
docker build -t flower-prediction .
docker run -p 5000:5000 flower-prediction
```

### Option 3: Cloud Deployment (AWS/GCP/Azure)

```bash
# Upload to cloud storage
aws s3 cp production/ s3://your-bucket/flower-prediction/ --recursive

# Deploy to compute instance
# Install dependencies and run
```

## ⚙️ System Requirements

### Minimum Requirements
- **OS**: Windows 10, macOS 10.15, Ubuntu 18.04+
- **Python**: 3.8+
- **RAM**: 4GB
- **Storage**: 200MB free space
- **CPU**: 2 cores, 2GHz+

### Recommended Requirements
- **OS**: Latest stable OS
- **Python**: 3.10+
- **RAM**: 8GB+
- **Storage**: 1GB free space
- **CPU**: 4+ cores, 3GHz+
- **GPU**: NVIDIA GPU with CUDA support (optional, 10x faster)

## 🔧 Installation Steps

### Step 1: Environment Setup

```bash
# Create virtual environment
python -m venv flower_env

# Activate (Windows)
flower_env\Scripts\activate

# Activate (Linux/macOS)
source flower_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
# Run setup check
python setup.py

# Expected output:
# ✅ Python 3.10
# ✅ models/
# ✅ data/
# ✅ outputs/
# ✅ Dependencies installed
# ✅ PyTorch device: cpu/cuda
# ✅ Grid loaded: 225 cells
# ✅ Environmental data: 225 records
# ✅ SETUP COMPLETED!
```

### Step 3: Test Run

```bash
# Quick test
python predict.py --flower buckwheat --location "Test Location"

# Expected output:
# 🎯 PREDICTION REQUEST:
#    Species: buckwheat
#    Location: Test Location
# 🤖 Loading AI Model...
#    ✅ Model loaded on cpu
# 📂 Loading Data...
#    ✅ Grid: 225 cells
#    ✅ Environmental data: 225 records
# 🔍 Model 1: Hotspot Detection...
#    ✅ Detected: 7,302 hotspot pixels
# ✅ Model 2: Environmental Validation (buckwheat)...
#    ✅ Validated: 15 hotspots
# 💾 Saving Results...
#    ✅ Saved: outputs/hotspots_buckwheat_YYYYMMDD_HHMMSS.geojson
# 🎉 PREDICTION COMPLETED
```

## 🌐 Web API Deployment (Optional)

Create `api.py`:

```python
from flask import Flask, request, jsonify
import sys
sys.path.append('.')
from predict import FlowerPredictionPipeline

app = Flask(__name__)
pipeline = FlowerPredictionPipeline()

@app.route('/predict', methods=['POST'])
def predict_api():
    data = request.json
    species = data.get('species', 'buckwheat')
    location = data.get('location', 'Unknown')
    time_period = data.get('time', '2024-10')
    
    try:
        output_path, gdf = pipeline.predict(species, location, time_period)
        
        if gdf is not None:
            return jsonify({
                'status': 'success',
                'hotspots_count': len(gdf),
                'mean_kq_score': float(gdf['kq_score'].mean()),
                'output_file': str(output_path)
            })
        else:
            return jsonify({'status': 'error', 'message': 'Prediction failed'})
            
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

Run API:
```bash
python api.py
# API available at: http://localhost:5000/predict
```

Test API:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"species": "buckwheat", "location": "Hà Giang", "time": "2024-10"}'
```

## 📊 Performance Optimization

### GPU Acceleration

```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify GPU
python -c "import torch; print(torch.cuda.is_available())"
```

### Memory Optimization

Edit `predict.py`:
```python
class Config:
    # Reduce memory usage
    TILE_SIZE = 128  # Default: 256
    BATCH_SIZE = 1   # Process one at a time
```

### Parallel Processing

```python
# For multiple predictions
import multiprocessing as mp

def batch_predict(species_list):
    with mp.Pool(mp.cpu_count()) as pool:
        results = pool.map(pipeline.predict, species_list)
    return results
```

## 🔒 Security Considerations

### Input Validation
- Validate species names against allowed list
- Sanitize file paths
- Limit file upload sizes

### API Security
```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["10 per minute"]
)

@app.route('/predict', methods=['POST'])
@limiter.limit("5 per minute")
def predict_api():
    # ... prediction logic
```

## 📈 Monitoring & Logging

### Basic Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('flower_prediction.log'),
        logging.StreamHandler()
    ]
)
```

### Performance Monitoring

```python
import time
import psutil

def monitor_prediction():
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss / 1024**2
    
    # Run prediction
    result = pipeline.predict(...)
    
    end_time = time.time()
    end_memory = psutil.Process().memory_info().rss / 1024**2
    
    print(f"Processing time: {end_time - start_time:.2f}s")
    print(f"Memory usage: {end_memory - start_memory:.1f}MB")
```

## 🆘 Troubleshooting

### Common Issues

**"ModuleNotFoundError"**
```bash
pip install -r requirements.txt
python setup.py
```

**"CUDA out of memory"**
```python
# Force CPU usage
Config.DEVICE = 'cpu'
```

**"Permission denied"**
```bash
# Linux/macOS
chmod +x predict.py
sudo chown -R $USER:$USER production/
```

**"No hotspots found"**
- Check species configuration
- Verify input data quality
- Adjust thresholds in YAML files

### Debug Mode

```bash
# Enable verbose logging
python predict.py --verbose --flower buckwheat
```

### Health Check

```bash
# System health check
python -c "
import torch
import pandas as pd
import geopandas as gpd
print('✅ All imports successful')
print(f'PyTorch: {torch.__version__}')
print(f'Device: {torch.cuda.is_available()}')
"
```

## 📞 Support

### Self-Help
1. Check logs in `flower_prediction.log`
2. Verify system requirements
3. Run `python setup.py` to diagnose issues
4. Check file permissions and paths

### Performance Issues
- Use GPU if available
- Reduce tile size for memory constraints
- Process smaller regions for faster results

### Accuracy Issues
- Fine-tune species configurations
- Validate input data quality
- Adjust environmental thresholds

---

**Deployment Guide v1.0**  
**Compatible with**: Python 3.8+, PyTorch 2.0+  
**Last Updated**: October 2025