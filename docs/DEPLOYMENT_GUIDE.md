# 📘 Deployment Guide - From Zero to model.pt + hotspots.geojson

## Hướng dẫn triển khai toàn diện hệ thống Flower Bloom Hotspot Detection

---

## 📑 Mục lục

1. [Prerequisites](#1-prerequisites)
2. [Account Setup](#2-account-setup)
3. [Environment Setup](#3-environment-setup)
4. [Data Preparation](#4-data-preparation)
5. [Model Training](#5-model-training)
6. [Inference Pipeline](#6-inference-pipeline)
7. [Troubleshooting](#7-troubleshooting)
8. [Advanced Configuration](#8-advanced-configuration)

---

## 1. Prerequisites

### Phần cứng yêu cầu:
- **GPU**: NVIDIA GPU với ≥8GB VRAM (khuyến nghị RTX 3060 trở lên)
- **RAM**: ≥16GB
- **Storage**: ≥100GB free space (cho satellite data)

### Phần mềm yêu cầu:
- Python 3.8 - 3.11
- CUDA 11.8+ (cho PyTorch GPU)
- Git

---

## 2. Account Setup

### 2.1. Google Cloud Platform (Earth Engine)

**Bước 1**: Tạo Google Cloud Project
1. Truy cập: https://console.cloud.google.com/
2. Tạo new project (ví dụ: `flower-detection-2024`)
3. Copy **Project ID** (sẽ dùng sau)

**Bước 2**: Kích hoạt Earth Engine API
1. Vào: https://console.cloud.google.com/apis/library/earthengine.googleapis.com
2. Click "ENABLE"
3. Đợi vài phút để API active

**Bước 3**: Register Earth Engine
1. Truy cập: https://code.earthengine.google.com/register
2. Chọn project vừa tạo
3. Hoàn tất registration (có thể mất 1-2 ngày approval)

**Bước 4**: Authentication (Local Machine)
```powershell
# Cài đặt Earth Engine CLI
pip install earthengine-api

# Authenticate
earthengine authenticate

# Set default project
earthengine set_project "your-project-id"
```

**Bước 5**: Authentication (Google Colab)
```python
# Code này đã tích hợp sẵn trong notebooks
import ee
ee.Authenticate()
ee.Initialize(project='your-project-id')
```

---

### 2.2. NASA Earthdata (GES DISC)

**Bước 1**: Đăng ký account
1. Truy cập: https://urs.earthdata.nasa.gov/users/new
2. Điền form đăng ký (FREE)
3. Verify email

**Bước 2**: Approve các applications
1. Login: https://urs.earthdata.nasa.gov/
2. Vào "My Profile" > "Applications" > "Authorized Apps"
3. Approve các apps:
   - **NASA GESDISC DATA ARCHIVE**
   - **Earthdata Search**

**Bước 3**: Set credentials (Windows PowerShell)
```powershell
# Tạo .env file
@"
EARTHDATA_USERNAME=your_username
EARTHDATA_PASSWORD=your_password
"@ | Out-File -FilePath .env -Encoding utf8

# Hoặc set environment variables
[System.Environment]::SetEnvironmentVariable('EARTHDATA_USERNAME', 'your_username', 'User')
[System.Environment]::SetEnvironmentVariable('EARTHDATA_PASSWORD', 'your_password', 'User')
```

---

## 3. Environment Setup

### 3.1. Clone Repository
```powershell
cd D:\
git clone https://github.com/your-repo/Neural_Nova_2.git
cd Neural_Nova_2
```

### 3.2. Create Conda Environment
```powershell
# Tạo environment với Python 3.10
conda create -n plantgpu python=3.10 -y
conda activate plantgpu

# Cài đặt PyTorch với CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Cài đặt dependencies
pip install -r requirements.txt

# Verify CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 3.3. Update requirements.txt (nếu cần)
Thêm các packages mới:
```txt
earthengine-api>=0.1.360
geemap>=0.26.0
requests>=2.31.0
```

---

## 4. Data Preparation

### 4.1. Configure Pipeline
Edit `configs/pipeline_config.yaml`:
```yaml
sentinel2:
  gee_project_id: "your-project-id"  # ← THAY ĐỔI

environmental:
  # Đã set EARTHDATA_USERNAME, EARTHDATA_PASSWORD ở bước 2.2
```

### 4.2. Create Grid
```powershell
python src\data\create_grid.py `
  --bounds "104.5,22.0,106.0,23.5" `
  --output "data\grid\master_grid.geojson"

# Output: 225 grid cells created
```

### 4.3. Download Sentinel-2 Data (GEE)
```powershell
python scripts\prepare_training_data.py `
  --gee-project "your-project-id" `
  --tile-size 256 `
  --overlap 32

# Output:
#   - data/processed/training/images/*.tif
#   - data/processed/training/training_manifest.csv
```

**Expected time**: 30-60 phút (tùy số AOIs)

### 4.4. Generate Pseudo-labels
```powershell
python scripts\labeling_assistant.py `
  --manifest "data\processed\training\training_manifest.csv" `
  --ari-percentile 85 `
  --visualize `
  --n-samples 20

# Output:
#   - data/processed/training/masks/*.png
#   - data/processed/training/visualization/*.png
```

**⚠️ MANUAL STEP**: Review và refine masks:
```powershell
# Mở QGIS
# Add Raster Layer: data/processed/training/images/tile_0000.tif
# Add Raster Layer: data/processed/training/masks/tile_0000.png
# Edit masks using Digitizing Toolbar
```

### 4.5. Download Environmental Data (NASA GES DISC)
```powershell
# Set credentials first (nếu chưa)
$env:EARTHDATA_USERNAME="your_username"
$env:EARTHDATA_PASSWORD="your_password"

# Run download script
python -c "
from src.data.gesdics_downloader import GESDISCDownloader, EnvironmentalDataProcessor

downloader = GESDISCDownloader()

# CO2
co2_files = downloader.batch_download(
    'co2', '2024-01-01', '2024-12-31',
    'data/raw/environmental/co2',
    bbox=(104.5, 22.0, 106.0, 23.5)
)

# Temperature
temp_files = downloader.batch_download(
    'temperature', '2024-01-01', '2024-12-31',
    'data/raw/environmental/temperature',
    bbox=(104.5, 22.0, 106.0, 23.5)
)

# Humidity
hum_files = downloader.batch_download(
    'soil_moisture', '2024-01-01', '2024-12-31',
    'data/raw/environmental/humidity',
    bbox=(104.5, 22.0, 106.0, 23.5)
)

# Aggregate to grid
processor = EnvironmentalDataProcessor('data/grid/master_grid.geojson')
unified = processor.prepare_model2_input(
    co2_files, temp_files, hum_files,
    'data/processed/unified_dataset.parquet'
)
print(f'✅ Unified dataset: {len(unified)} records')
"
```

**Expected time**: 2-4 giờ (download + processing)

---

## 5. Model Training

### 5.1. Prepare Training Script
Tạo `scripts/train_model1.py` (simplified version):

```python
import torch
import sys
sys.path.append('.')

from src.models.model1_unet import UNetFlowerDetector, CombinedLoss
from src.data.dataset import create_dataloaders
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import yaml

# Load config
with open('configs/training_config.yaml') as f:
    config = yaml.safe_load(f)

# Create dataloaders
train_loader, val_loader = create_dataloaders(
    images_dir=config['data']['train_images_dir'],
    masks_dir=config['data']['train_masks_dir'],
    batch_size=config['training']['batch_size'],
    num_workers=4,
    train_split=0.8
)

# Model
model = UNetFlowerDetector(in_channels=7, classes=1)
model = model.to('cuda')

# Optimizer & Loss
optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'])
scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5)
criterion = CombinedLoss()

# Training loop
best_iou = 0
for epoch in range(config['training']['num_epochs']):
    model.train()
    for batch in train_loader:
        images, masks = batch
        images, masks = images.to('cuda'), masks.to('cuda')
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
    
    # Validation
    model.eval()
    val_iou = compute_iou(model, val_loader)  # Implement this
    scheduler.step(val_iou)
    
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), 'models/pretrained/model.pt')
        print(f'Epoch {epoch}: IoU={val_iou:.4f} - Model saved')
```

### 5.2. Train Model 1
```powershell
python scripts\train_model1.py `
  --config configs\training_config.yaml `
  --device cuda

# Monitor với TensorBoard
tensorboard --logdir logs\tensorboard
# Mở browser: http://localhost:6006
```

**Expected time**: 4-8 giờ (100 epochs với GPU)

**Target metrics**:
- Train IoU: >0.85
- Val IoU: >0.75
- Val Dice: >0.80

---

## 6. Inference Pipeline

### 6.1. Verify Model & Data
```powershell
# Check model exists
ls models\pretrained\model.pt

# Check environmental data
python -c "import pandas as pd; df = pd.read_parquet('data/processed/unified_dataset.parquet'); print(f'Grid cells: {len(df)}')"

# Check grid
python -c "import geopandas as gpd; gdf = gpd.read_file('data/grid/master_grid.geojson'); print(f'Grid cells: {len(gdf)}')"
```

### 6.2. Run Complete Pipeline
```powershell
python run_pipeline.py `
  --model1 models\pretrained\model.pt `
  --species-config configs\species\buckwheat.yaml `
  --grid data\grid\master_grid.geojson `
  --env-data data\processed\unified_dataset.parquet `
  --image data\raw\sentinel2\ha_giang_tam_giac_mach_7ch.tif `
  --output outputs\geojson\hotspots.geojson `
  --device cuda
```

**Expected time**: 15-30 phút

### 6.3. Verify Output
```powershell
# Check GeoJSON
python -c "
import geopandas as gpd
gdf = gpd.read_file('outputs/geojson/hotspots.geojson')
print(f'Total hotspots: {len(gdf)}')
print(f'Accepted: {(gdf[\"validation_status\"] == \"ACCEPT\").sum()}')
print(f'Rejected: {(gdf[\"validation_status\"] == \"REJECT\").sum()}')
print(gdf.head())
"
```

### 6.4. Visualize in QGIS
1. Mở QGIS
2. Layer > Add Layer > Add Vector Layer
3. Source: `outputs/geojson/hotspots.geojson`
4. Thêm basemap: Web > QuickMapServices > OSM Standard
5. Style hotspots:
   - Rule-based styling
   - Rule 1: `"validation_status" = 'ACCEPT'` → Green
   - Rule 2: `"validation_status" = 'REJECT'` → Red

---

## 7. Troubleshooting

### ❌ Error: "CUDA out of memory"
**Giải pháp**:
```yaml
# Edit configs/training_config.yaml
training:
  batch_size: 8  # Giảm từ 16
  mixed_precision: true  # Bật FP16
```

### ❌ Error: "Earth Engine authentication failed"
**Giải pháp**:
```powershell
earthengine authenticate --force
earthengine set_project "your-project-id"
```

### ❌ Error: "NASA Earthdata 401 Unauthorized"
**Giải pháp**:
```powershell
# Kiểm tra credentials
$env:EARTHDATA_USERNAME
$env:EARTHDATA_PASSWORD

# Re-approve applications
# Vào: https://urs.earthdata.nasa.gov/profile
```

### ❌ Error: "No hotspots accepted (all REJECT)"
**Nguyên nhân**: KQ threshold quá cao hoặc environmental data kém chất lượng

**Giải pháp**:
```yaml
# Edit configs/species/buckwheat.yaml
validation:
  kq_min: 0.50  # Giảm từ 0.60
```

### ❌ Model không converge (loss không giảm)
**Giải pháp**:
```yaml
# Kiểm tra data quality
# - Review pseudo-labels: data/processed/training/visualization/
# - Tăng số lượng labeled data (target: 500-1000 tiles)
# - Giảm learning rate

training:
  learning_rate: 0.00005  # Giảm từ 0.0001
```

---

## 8. Advanced Configuration

### 8.1. Optimize Model 2 Weights (Optional)
```python
# scripts/optimize_model2_weights.py
import optuna
from src.models.model2_validator import EnvironmentalValidator

def objective(trial):
    w_co2 = trial.suggest_float('w_co2', 0.0, 0.5)
    w_temp = trial.suggest_float('w_temp', 0.2, 0.6)
    w_hum = trial.suggest_float('w_hum', 0.1, 0.5)
    w_ndvi = trial.suggest_float('w_ndvi', 0.1, 0.3)
    
    # Normalize weights
    total = w_co2 + w_temp + w_hum + w_ndvi
    weights = [w_co2/total, w_temp/total, w_hum/total, w_ndvi/total]
    
    # Evaluate on labeled validation data
    f1_score = evaluate_weights(weights, validation_data)
    return f1_score

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)

print(f'Best weights: {study.best_params}')
```

### 8.2. Batch Processing Multiple Species
```powershell
# Loop through species configs
foreach ($species in @('buckwheat', 'lotus', 'cherry_blossom')) {
    python run_pipeline.py `
      --species-config "configs\species\$species.yaml" `
      --output "outputs\geojson\hotspots_$species.geojson"
}
```

### 8.3. Automated Monthly Updates
```powershell
# Create scheduled task (Windows Task Scheduler)
# Script: monthly_update.ps1

$today = Get-Date
$start = $today.AddMonths(-1).ToString("yyyy-MM-dd")
$end = $today.ToString("yyyy-MM-dd")

python scripts\prepare_training_data.py --start $start --end $end
python run_pipeline.py --output "outputs\geojson\hotspots_$($today.ToString('yyyyMM')).geojson"
```

---

## 📝 Checklist hoàn chỉnh

- [ ] **Account Setup**
  - [ ] Google Cloud Project tạo + Earth Engine enabled
  - [ ] NASA Earthdata account đăng ký + apps approved
- [ ] **Environment**
  - [ ] Conda environment `plantgpu` tạo
  - [ ] CUDA available: `torch.cuda.is_available() == True`
  - [ ] All dependencies installed
- [ ] **Data**
  - [ ] Grid created: `data/grid/master_grid.geojson`
  - [ ] Sentinel-2 downloaded: `data/raw/sentinel2/*.tif`
  - [ ] Environmental data downloaded: `data/raw/environmental/`
  - [ ] Unified dataset: `data/processed/unified_dataset.parquet`
- [ ] **Training**
  - [ ] Pseudo-labels generated: `data/processed/training/masks/*.png`
  - [ ] Labels manually refined (sample check)
  - [ ] Model 1 trained: `models/pretrained/model.pt`
  - [ ] Validation IoU > 0.75
- [ ] **Inference**
  - [ ] Pipeline executed successfully
  - [ ] GeoJSON created: `outputs/geojson/hotspots.geojson`
  - [ ] Visualized in QGIS
  - [ ] Acceptance rate reasonable (>20%)

---

## 🎯 Expected Final Outputs

1. **model.pt** (PyTorch trained model)
   - Location: `models/pretrained/model.pt`
   - Size: ~100 MB
   - Validation IoU: >0.75

2. **hotspots.geojson** (Validated hotspots)
   - Location: `outputs/geojson/hotspots.geojson`
   - Format: GeoJSON (EPSG:4326)
   - Properties:
     - `hotspot_id`: Unique ID
     - `kq_score`: Final validation score (0-1)
     - `m_score`: Instability score
     - `validation_status`: "ACCEPT" | "REJECT"
     - `species`: Flower species
     - `grid_cell_id`: Associated grid cell
     - Alphas: `co2_alpha`, `temperature_alpha`, `humidity_alpha`, `ndvi_alpha`

---

## 📚 Additional Resources

- [Google Earth Engine Docs](https://developers.google.com/earth-engine)
- [NASA Earthdata](https://earthdata.nasa.gov/)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Segmentation Models PyTorch](https://smp.readthedocs.io/)

---

**Last Updated**: 2025-01-14  
**Author**: Neural Nova Team  
**Contact**: support@neural-nova.ai
