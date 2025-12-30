# Hướng dẫn Sử dụng Chi tiết

## Mục lục
1. [Cài đặt Môi trường](#1-cài-đặt-môi-trường)
2. [Chuẩn bị Dữ liệu](#2-chuẩn-bị-dữ-liệu)
3. [Huấn luyện Model 1](#3-huấn-luyện-model-1)
4. [Hiệu chỉnh Model 2](#4-hiệu-chỉnh-model-2)
5. [Chạy Pipeline](#5-chạy-pipeline)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Cài đặt Môi trường

### 1.1. Tạo môi trường Python

```powershell
# Di chuyển vào thư mục dự án
cd d:\Neural_Nova_2

# Tạo virtual environment
python -m venv venv

# Kích hoạt
.\venv\Scripts\Activate.ps1

# Nếu gặp lỗi execution policy:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 1.2. Cài đặt Dependencies

```powershell
# Cài đặt tất cả packages
pip install -r requirements.txt

# Nếu cài PyTorch với CUDA:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Kiểm tra CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### 1.3. Đăng ký API Keys

Tạo file `.env` trong thư mục gốc:

```env
# Copernicus Sentinel Hub
COPERNICUS_USERNAME=your_email@example.com
COPERNICUS_PASSWORD=your_password

# NASA Earthdata
NASA_USERNAME=your_nasa_username
NASA_PASSWORD=your_nasa_password

# (Optional) Microsoft Planetary Computer
PLANETARY_COMPUTER_KEY=your_subscription_key
```

**Hướng dẫn đăng ký:**
- Sentinel Hub: https://scihub.copernicus.eu/dhus/#/self-registration
- NASA Earthdata: https://urs.earthdata.nasa.gov/users/new

---

## 2. Chuẩn bị Dữ liệu

### 2.1. Tạo Lưới Không gian địa lý

```powershell
# Ví dụ: Tạo lưới cho vùng Hà Giang, Việt Nam
python src/data/create_grid.py `
    --bounds "22.0,104.5,23.5,106.0" `
    --grid-size 0.1 `
    --output data/grid/hagiang_grid.geojson `
    --format geojson
```

**Tham số:**
- `--bounds`: "lat_min,lon_min,lat_max,lon_max"
- `--grid-size`: Kích thước ô (độ), mặc định 0.1
- `--output`: Đường dẫn file đầu ra
- `--format`: geojson, shapefile, hoặc gpkg

### 2.2. Tải và Xử lý Sentinel-2

```powershell
# Xử lý một scene Sentinel-2 đã tải về
python src/data/sentinel2_processor.py `
    --scene-dir "data/raw/sentinel2/S2A_MSIL2A_20231015T032731_N0509_R018_T48QWJ" `
    --output-dir "data/processed/sentinel2/20231015" `
    --resolution 10
```

**Kết quả:**
- NDVI.tif
- EVI.tif
- SAVI.tif
- NDRE.tif

### 2.3. Xử lý Dữ liệu Môi trường

```powershell
# Xử lý file NetCDF môi trường
python src/data/environmental_processor.py `
    --grid data/grid/hagiang_grid.geojson `
    --co2-nc data/raw/environmental/co2_2022_2025.nc `
    --temp-nc data/raw/environmental/temperature_2022_2025.nc `
    --humidity-nc data/raw/environmental/humidity_2022_2025.nc `
    --output data/processed/unified_dataset.parquet
```

**Cấu trúc dữ liệu đầu ra:**

| Cột | Kiểu | Mô tả |
|-----|------|-------|
| grid_cell_id | str | ID ô lưới |
| timestamp | datetime | Thời điểm |
| latitude_center | float | Vĩ độ tâm ô |
| longitude_center | float | Kinh độ tâm ô |
| median_co2 | float | CO₂ (ppm) |
| median_temperature | float | Nhiệt độ (°C) |
| median_humidity | float | Độ ẩm (%) |
| median_ndvi | float | NDVI |

---

## 3. Huấn luyện Model 1

### 3.1. Chuẩn bị Dữ liệu Huấn luyện

Tổ chức dữ liệu theo cấu trúc:

```
data/processed/training/
├── images/
│   ├── sample_001.tif  (7 channels: R,G,B,NIR,NDVI,EVI,SAVI)
│   ├── sample_002.tif
│   └── ...
└── masks/
    ├── sample_001.png  (binary mask: 0=background, 255=hotspot)
    ├── sample_002.png
    └── ...
```

### 3.2. Chỉnh sửa Config

Mở `configs/training_config.yaml` và cập nhật:

```yaml
data:
  train_images_dir: "data/processed/training/images"
  train_masks_dir: "data/processed/training/masks"
  val_images_dir: "data/processed/validation/images"
  val_masks_dir: "data/processed/validation/masks"
  image_size: 256
  in_channels: 7

training:
  batch_size: 16
  max_epochs: 100
  learning_rate: 0.0001

checkpointing:
  save_dir: "models/checkpoints"
```

### 3.3. Chạy Huấn luyện

```powershell
# Huấn luyện từ đầu
python src/models/train_model1.py `
    --config configs/training_config.yaml `
    --device cuda

# Resume từ checkpoint
python src/models/train_model1.py `
    --config configs/training_config.yaml `
    --resume models/checkpoints/checkpoint_epoch_50.pth `
    --device cuda
```

### 3.4. Monitor Training

```powershell
# Mở TensorBoard
tensorboard --logdir logs
# Truy cập: http://localhost:6006
```

**Metrics quan trọng:**
- `train_loss`: Loss trên tập train
- `val_loss`: Loss trên tập validation
- `val_iou`: IoU trên tập validation (càng cao càng tốt)
- `val_dice`: Dice coefficient (càng cao càng tốt)

---

## 4. Hiệu chỉnh Model 2

### 4.1. Phương pháp 1: Thủ công

Chỉnh sửa file `configs/species/buckwheat.yaml`:

```yaml
species_name: "Buckwheat"

weights:
  co2: 0.15
  temperature: 0.40
  humidity: 0.25
  ndvi: 0.20

threshold:
  kq_min: 0.60
  kq_max: 1.01
```

**Nguyên tắc:**
- Tổng weights = 1.0
- Tăng weight cho biến quan trọng nhất
- Điều chỉnh threshold dựa trên thử nghiệm

### 4.2. Phương pháp 2: Tối ưu hóa Tự động

Tạo file CSV với các vị trí đã biết:

```csv
grid_cell_id,label
grid_22.50_105.20,good
grid_22.55_105.25,good
grid_22.60_105.30,bad
grid_22.65_105.35,bad
```

Chạy optimization:

```powershell
python src/models/optimize_weights.py `
    --env-data data/processed/unified_dataset.parquet `
    --labels data/labeled_locations.csv `
    --species buckwheat `
    --output configs/species/buckwheat_optimized.yaml
```

### 4.3. Test Model 2

```powershell
# Test trên một ô lưới
python src/models/model2_validator.py `
    --species-config configs/species/buckwheat.yaml `
    --env-data data/processed/unified_dataset.parquet `
    --grid-id "grid_22.50_105.20" `
    --use-cv
```

**Kết quả mẫu:**

```
=== Kết quả Xác thực ===
Grid Cell ID: grid_22.50_105.20
Species: Buckwheat

Alpha values:
  co2: 412.5000
  temperature: 18.3000
  humidity: 62.5000
  ndvi: 0.7200

Epsilon values:
  co2: 0.0150
  temperature: 0.0320
  humidity: 0.0280
  ndvi: 0.0450

M (instability): 0.1200
KQ (final score): 0.7850
Threshold: [0.60, 1.01]

>>> DECISION: ACCEPT (within_threshold) <<<
```

---

## 5. Chạy Pipeline

### 5.1. Pipeline Hoàn chỉnh

```powershell
python run_pipeline.py `
    --model1 models/pretrained/model.pt `
    --species-config configs/species/buckwheat.yaml `
    --grid data/grid/hagiang_grid.geojson `
    --env-data data/processed/unified_dataset.parquet `
    --image data/processed/sentinel2/hagiang_composite.tif `
    --output outputs/geojson/hotspots_buckwheat.geojson `
    --device cuda
```

### 5.2. Visualize Kết quả

Mở file GeoJSON trong QGIS hoặc online:
- https://geojson.io/
- https://kepler.gl/

Hoặc dùng Python:

```python
import geopandas as gpd
import matplotlib.pyplot as plt

# Đọc kết quả
gdf = gpd.read_file('outputs/geojson/hotspots_buckwheat.geojson')

# Vẽ bản đồ
fig, ax = plt.subplots(figsize=(12, 10))
gdf.plot(ax=ax, column='kq_score', cmap='YlOrRd', legend=True)
plt.title('Flower Bloom Hotspots - KQ Score')
plt.show()
```

### 5.3. Phân tích Kết quả

```python
import pandas as pd

# Load GeoJSON
gdf = gpd.read_file('outputs/geojson/hotspots_buckwheat.geojson')

# Thống kê
print(f"Tổng số hotspots: {len(gdf)}")
print(f"KQ score trung bình: {gdf['kq_score'].mean():.3f}")
print(f"M score trung bình: {gdf['instability_score_M'].mean():.3f}")

# Top 10 hotspots tốt nhất
top10 = gdf.nlargest(10, 'kq_score')[['hotspot_id', 'kq_score', 'grid_cell_id']]
print("\nTop 10 Hotspots:")
print(top10)
```

---

## 6. Troubleshooting

### Lỗi Thường gặp

#### 6.1. CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Giải pháp:**
- Giảm batch_size trong config (16 → 8 → 4)
- Giảm image_size (256 → 128)
- Sử dụng mixed_precision: true

#### 6.2. Import Error

```
ModuleNotFoundError: No module named 'rasterio'
```

**Giải pháp:**

```powershell
# Cài đặt lại dependencies
pip install -r requirements.txt --force-reinstall

# Kiểm tra
python -c "import rasterio; print(rasterio.__version__)"
```

#### 6.3. File Not Found

```
FileNotFoundError: [Errno 2] No such file or directory
```

**Giải pháp:**
- Kiểm tra đường dẫn (dùng đường dẫn tuyệt đối)
- Đảm bảo file tồn tại: `Test-Path <file_path>`

#### 6.4. Validation Accuracy thấp

**Nguyên nhân:**
- Dữ liệu training không đủ
- Overfitting
- Threshold không phù hợp

**Giải pháp:**
- Tăng dữ liệu training (data augmentation)
- Early stopping
- Điều chỉnh learning rate
- Thử các encoder khác (resnet50, efficientnet)

#### 6.5. Không có Hotspot nào được Accept

**Nguyên nhân:**
- Threshold Model 2 quá khắt khe
- M score quá cao (môi trường bất ổn)

**Giải pháp:**
- Giảm kq_min trong species config
- Kiểm tra dữ liệu môi trường có bị missing không
- Thử use_cv_epsilon=False

---

## 7. Best Practices

### 7.1. Data Quality

✅ **Luôn kiểm tra:**
- Cloud coverage < 20% cho Sentinel-2
- Temporal resolution đủ dày (ít nhất 1 tuần/điểm)
- Missing data < 10%

### 7.2. Model Training

✅ **Luôn nhớ:**
- Lưu checkpoint mỗi epoch
- Monitor cả train và val metrics
- Sử dụng early stopping
- Test trên data hoàn toàn mới

### 7.3. Model Deployment

✅ **Khuyến nghị:**
- Sử dụng Docker để deploy
- Version control cho models (MLflow)
- Log tất cả predictions
- A/B testing với nhiều configs

---

## 8. Liên hệ & Support

**Issues:** https://github.com/your-repo/issues  
**Email:** neural.nova.team@example.com  
**Documentation:** https://your-docs-site.com

---

**Cập nhật:** October 2025  
**Version:** 1.0.0
