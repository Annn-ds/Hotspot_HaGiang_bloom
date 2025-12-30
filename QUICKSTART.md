# Quick Start Guide

## 🚀 Bắt đầu nhanh trong 5 phút

### Bước 1: Kiểm tra môi trường

```powershell
# Kích hoạt conda environment
conda activate plantgpu

# Kiểm tra Python
python --version
# Output: Python 3.10.18

# Kiểm tra PyTorch + CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Bước 2: Test module tạo lưới (đã hoàn thành ✅)

```powershell
# Tạo lưới cho Hà Giang
python src/data/create_grid.py --bounds "22.0,104.5,23.5,106.0" --output data/grid/master_grid.geojson

# Kết quả: 225 ô lưới đã được tạo
```

### Bước 3: Demo Model 2 với dữ liệu mẫu

Mở Jupyter Notebook:

```powershell
jupyter notebook notebooks/02_model2_validation_demo.ipynb
```

Notebook này sẽ:
- Tạo dữ liệu môi trường mẫu
- Demo thuật toán Model 2 (α, ε, M, KQ)
- So sánh ô lưới ổn định vs bất ổn
- Trực quan hóa kết quả

### Bước 4: Xem cấu trúc dữ liệu đã tạo

```powershell
# Xem lưới
python -c "import geopandas as gpd; gdf = gpd.read_file('data/grid/master_grid.geojson'); print(gdf.head()); print(f'\nTổng số ô: {len(gdf)}')"
```

---

## 📊 Workflow Hoàn chỉnh (Khi có dữ liệu thực)

### 1. Thu thập dữ liệu Sentinel-2

```powershell
# Xử lý scene Sentinel-2 (thay <path> bằng đường dẫn thực)
python src/data/sentinel2_processor.py \
    --scene-dir "data/raw/sentinel2/S2A_MSIL2A_20231015_..." \
    --output-dir "data/processed/sentinel2/20231015" \
    --resolution 10
```

**Output:** NDVI.tif, EVI.tif, SAVI.tif, NDRE.tif

### 2. Thu thập dữ liệu môi trường

```powershell
python src/data/environmental_processor.py \
    --grid data/grid/master_grid.geojson \
    --co2-nc data/raw/environmental/co2_2022_2025.nc \
    --temp-nc data/raw/environmental/temperature_2022_2025.nc \
    --humidity-nc data/raw/environmental/humidity_2022_2025.nc \
    --output data/processed/unified_dataset.parquet
```

**Output:** unified_dataset.parquet (dữ liệu môi trường đã tổng hợp)

### 3. Chạy Pipeline End-to-End

```powershell
python run_pipeline.py \
    --model1 models/pretrained/model.pt \
    --species-config configs/species/buckwheat.yaml \
    --grid data/grid/master_grid.geojson \
    --env-data data/processed/unified_dataset.parquet \
    --image data/processed/sentinel2/composite.tif \
    --output outputs/geojson/hotspots_buckwheat.geojson \
    --device cuda
```

**Output:** hotspots_buckwheat.geojson (điểm nóng đã xác thực)

---

## 🔍 Kiểm tra Kết quả

### Xem GeoJSON trong Python

```python
import geopandas as gpd
import matplotlib.pyplot as plt

# Đọc kết quả
gdf = gpd.read_file('outputs/geojson/hotspots_buckwheat.geojson')

print(f"Tổng số hotspots: {len(gdf)}")
print(f"KQ score trung bình: {gdf['kq_score'].mean():.3f}")

# Vẽ bản đồ
gdf.plot(column='kq_score', cmap='YlOrRd', legend=True, figsize=(12, 10))
plt.title('Flower Bloom Hotspots')
plt.show()
```

### Xem trong QGIS

1. Mở QGIS
2. Layer → Add Layer → Add Vector Layer
3. Chọn file `outputs/geojson/hotspots_buckwheat.geojson`
4. Symbology → Style by `kq_score`

### Xem online

Upload file lên https://geojson.io/ hoặc https://kepler.gl/

---

## 📝 Tóm tắt Các File Quan trọng

| File | Mô tả | Trạng thái |
|------|-------|-----------|
| `data/grid/master_grid.geojson` | Lưới 225 ô | ✅ Đã tạo |
| `configs/species/buckwheat.yaml` | Config loài tam giác mạch | ✅ Có sẵn |
| `notebooks/01_grid_creation_demo.ipynb` | Demo tạo lưới | ✅ Có sẵn |
| `notebooks/02_model2_validation_demo.ipynb` | Demo Model 2 | ✅ Có sẵn |
| `models/pretrained/model.pt` | Model U-Net | ⏳ Cần training |
| `data/processed/unified_dataset.parquet` | Dữ liệu môi trường | ⏳ Cần thu thập |

---

## 🎯 Các Bước Tiếp theo

### Ngắn hạn (Demo & Testing)
1. ✅ Chạy notebook `01_grid_creation_demo.ipynb`
2. ✅ Chạy notebook `02_model2_validation_demo.ipynb`
3. ⏳ Test Model 2 với các config loài khác (lotus, cherry_blossom)

### Trung hạn (Thu thập dữ liệu)
1. ⏳ Đăng ký tài khoản Copernicus & NASA Earthdata
2. ⏳ Tải dữ liệu Sentinel-2 cho Hà Giang (2022-2025)
3. ⏳ Tải dữ liệu môi trường (CO₂, nhiệt độ, độ ẩm)
4. ⏳ Xử lý và tổng hợp dữ liệu

### Dài hạn (Training & Deployment)
1. ⏳ Gán nhãn dữ liệu cho Model 1 (ảnh + masks)
2. ⏳ Huấn luyện Model 1 (U-Net)
3. ⏳ Optimize weights cho Model 2
4. ⏳ Chạy pipeline hoàn chỉnh
5. ⏳ Deploy lên cloud (Docker + Kubernetes)

---

## 💡 Tips & Tricks

### Tăng tốc độ xử lý

```python
# Sử dụng multiprocessing
from multiprocessing import Pool

def process_tile(tile):
    # Xử lý tile...
    return result

with Pool(8) as p:
    results = p.map(process_tile, tiles)
```

### Kiểm tra CUDA memory

```python
import torch

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
```

### Debug Model 2

```python
from src.models.model2_validator import EnvironmentalValidator

validator = EnvironmentalValidator(
    'configs/species/buckwheat.yaml',
    use_cv_epsilon=True
)

# Test với 1 ô
result = validator.validate_grid_cell('grid_22.50_105.20', env_data)
print(result)
```

---

## 🆘 Hỗ trợ

- **Tài liệu chi tiết:** [GUIDE.md](GUIDE.md)
- **Tóm tắt kỹ thuật:** [TECHNICAL_SUMMARY.md](TECHNICAL_SUMMARY.md)
- **README:** [README.md](README.md)

**Chúc bạn thành công! 🎉**
