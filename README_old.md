# Hệ thống Dự báo và Xác thực Điểm nóng Hoa nở
## Flower Bloom Hotspot Detection and Validation System

Hệ thống hai giai đoạn tiên tiến để xác định và xác thực các điểm nóng có khả năng hoa nở sử dụng dữ liệu vệ tinh đa phổ và dữ liệu môi trường chuỗi thời gian.

## 🎯 Mục tiêu Dự án

1. **Model 1 (Detection)**: Phát hiện điểm nóng tiềm năng từ ảnh vệ tinh Sentinel-2 sử dụng mô hình U-Net
2. **Model 2 (Validation)**: Xác thực điểm nóng dựa trên điều kiện môi trường (CO₂, nhiệt độ, độ ẩm, NDVI)

## 📁 Cấu trúc Dự án

```
Neural_Nova_2/
├── data/
│   ├── raw/
│   │   ├── sentinel2/          # Dữ liệu ảnh Sentinel-2 thô
│   │   └── environmental/      # Dữ liệu môi trường thô
│   ├── processed/              # Dữ liệu đã xử lý
│   └── grid/                   # Lưới không gian địa lý
├── models/
│   ├── checkpoints/            # Model checkpoints trong quá trình huấn luyện
│   └── pretrained/             # Model đã huấn luyện (model.pt)
├── src/
│   ├── data/                   # Module xử lý dữ liệu
│   ├── models/                 # Module mô hình (Model 1 & 2)
│   └── utils/                  # Các tiện ích hỗ trợ
├── configs/
│   ├── species/                # Cấu hình tham số cho từng loài hoa
│   └── training_config.yaml    # Cấu hình huấn luyện
├── notebooks/                  # Jupyter notebooks demo
├── outputs/
│   ├── geojson/               # Kết quả GeoJSON cuối cùng
│   └── visualizations/        # Trực quan hóa kết quả
└── run_pipeline.py            # Script chính chạy toàn bộ pipeline

```

## 🎯 Quick Start

### Option 1: Google Colab (Khuyến nghị cho người mới)
1. Mở notebook: `notebooks/03_end_to_end_colab.ipynb`
2. Upload lên Google Colab
3. Chạy từng cell theo thứ tự
4. Download `model.pt` và `hotspots.geojson` sau ~4-6 giờ

### Option 2: Local Machine (Yêu cầu GPU)
Xem hướng dẫn chi tiết: [DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)

### ⚡ Quick Demo (Without Training)
```bash
# 1. Tạo demo data
python scripts/create_demo_model.py
python scripts/create_demo_env_data.py

# 2. Chạy inference pipeline
python run_pipeline.py \
    --model1 models/pretrained/model.pt \
    --species-config configs/species/buckwheat.yaml \
    --grid data/grid/master_grid.geojson \
    --env-data data/processed/unified_dataset.parquet \
    --image data/processed/training/raw_composites/ha_giang_small_test_7ch.tif \
    --output outputs/geojson/hotspots.geojson
```

## 📊 Training Data Preparation

### ⚠️ Vấn đề: Quá ít training samples?
Hiện tại chỉ có **6 training samples** → Quá ít để train deep learning model.

### ✅ Giải pháp: Data Augmentation (6 → 66 samples trong 2 phút)
```bash
# Quick start: Tăng từ 6 → 66 samples
pip install albumentations
python scripts/quickstart_augment.py

# Hoặc manual workflow:
# 1. Generate synthetic masks (NDVI-based)
python scripts/generate_synthetic_masks.py --ndvi-threshold 0.3

# 2. Augment data (10x)
python scripts/augment_training_data.py --num-aug 10

# 3. Visualize results
python scripts/visualize_training_data.py
```

**Kết quả:**
- Original: 6 samples
- Augmented: **66 samples** (6 original + 60 augmented)
- Ready to train! 🚀

📖 Xem chi tiết: [AUGMENTATION_GUIDE.md](docs/AUGMENTATION_GUIDE.md)

### 🌍 (Optional) Download more geographic areas
```bash
# Download 5 vùng khác nhau (50-100 samples)
python scripts/download_more_training_areas.py
```

## 🚀 Hướng dẫn Cài đặt (Local)

### Bước 1: Clone repository và tạo conda environment

```powershell
cd D:\
git clone https://github.com/your-repo/Neural_Nova_2.git
cd Neural_Nova_2

# Tạo conda environment
conda create -n plantgpu python=3.10 -y
conda activate plantgpu
```

### Bước 2: Cài đặt dependencies

```powershell
# PyTorch với CUDA
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Dependencies

```powershell
pip install -r requirements.txt
```

### Bước 3: Cấu hình API Keys

Tạo file `.env` trong thư mục gốc:

```
# Sentinel Hub / Copernicus
COPERNICUS_USERNAME=your_username
COPERNICUS_PASSWORD=your_password

# NASA Earthdata
NASA_USERNAME=your_username
NASA_PASSWORD=your_password

# Optional: Planetary Computer
PLANETARY_COMPUTER_SUBSCRIPTION_KEY=your_key
```

## 📊 Workflow Tổng quan

### Giai đoạn 1: Data Engineering

```powershell
# Tạo lưới không gian địa lý
python src/data/create_grid.py --bounds "lat_min,lon_min,lat_max,lon_max"

# Thu thập và xử lý dữ liệu Sentinel-2
python src/data/download_sentinel2.py --start-date 2022-01-01 --end-date 2025-12-31

# Thu thập dữ liệu môi trường
python src/data/download_environmental.py --start-date 2022-01-01 --end-date 2025-12-31
```

### Giai đoạn 2: Training Model 1

```powershell
# Huấn luyện U-Net
python src/models/train_model1.py --config configs/training_config.yaml
```

### Giai đoạn 3: Inference & Validation

```powershell
# Chạy toàn bộ pipeline
python run_pipeline.py --roi-bounds "lat_min,lon_min,lat_max,lon_max" --species buckwheat --output outputs/geojson/hotspots.geojson
```

## 🌸 Cấu hình Loài Hoa

File cấu hình mẫu cho hoa tam giác mạch (`configs/species/buckwheat.yaml`):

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

## 🔧 Các Module Chính

### Module 1: Grid Generation (`src/data/create_grid.py`)
- Tạo lưới 0.1×0.1 độ (WGS84 EPSG:4326)
- Export GeoJSON cho toàn bộ ROI

### Module 2: Sentinel-2 Processing (`src/data/sentinel2_processor.py`)
- Tải ảnh Sentinel-2 L2A
- Lọc mây bằng SCL
- Tính VI: NDVI, EVI, SAVI, NDRE

### Module 3: Environmental Data (`src/data/environmental_processor.py`)
- Tải CO₂, nhiệt độ, độ ẩm từ NASA/ECMWF
- Tổng hợp không gian vào lưới
- Xử lý missing data bằng nearest neighbor

### Module 4: Model 1 - U-Net (`src/models/model1_unet.py`)
- Phân đoạn ngữ nghĩa cho điểm nóng
- Loss: 0.5×BCE + 0.5×Dice
- Optimizer: AdamW

### Module 5: Model 2 - Validator (`src/models/model2_validator.py`)
- Tính α (median), β, ε, M
- Tính KQ score
- Decision: Accept/Reject

## 📈 Đầu ra Cuối cùng

File `hotspots.geojson` chứa:

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [...]
      },
      "properties": {
        "hotspot_id": "HS_001",
        "species_name": "Buckwheat",
        "model1_confidence": 0.87,
        "grid_cell_id": "grid_21.5_105.2",
        "kq_score": 0.75,
        "instability_score_M": 0.15,
        "alpha_co2": 415.2,
        "alpha_temp": 22.5,
        "alpha_humidity": 65.3,
        "alpha_ndvi": 0.72
      }
    }
  ]
}
```

## 🔬 Jupyter Notebooks

1. `01_data_exploration.ipynb` - Khám phá dữ liệu
2. `02_grid_creation.ipynb` - Tạo và trực quan hóa lưới
3. `03_model1_training.ipynb` - Huấn luyện Model 1
4. `04_model2_calibration.ipynb` - Hiệu chỉnh trọng số Model 2
5. `05_end_to_end_demo.ipynb` - Demo pipeline hoàn chỉnh

## 📚 Tài liệu Tham khảo

- **Sentinel-2**: https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2
- **NASA GES DISC**: https://disc.gsfc.nasa.gov/
- **U-Net Paper**: https://arxiv.org/abs/1505.04597

## 🤝 Đóng góp

Dự án này được xây dựng theo kế hoạch kỹ thuật toàn diện cho hệ thống dự báo điểm nóng hoa nở.

## 📄 License

MIT License

---

**Phát triển bởi**: Neural Nova Team  
**Cập nhật lần cuối**: October 2025
