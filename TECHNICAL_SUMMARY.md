# Tóm tắt Kỹ thuật - Hệ thống Dự báo Điểm nóng Hoa nở

## 📋 Tổng quan Dự án

**Mục tiêu:** Xây dựng hệ thống hai giai đoạn để phát hiện và xác thực điểm nóng hoa nở từ dữ liệu vệ tinh và môi trường.

**Sản phẩm cuối:**
1. ✅ `model.pt` - Mô hình PyTorch đã huấn luyện
2. ✅ `hotspots.geojson` - File GeoJSON chứa điểm nóng đã xác thực

---

## 🏗️ Kiến trúc Hệ thống

### Giai đoạn 1: Phát hiện (Model 1)
- **Input:** Ảnh vệ tinh Sentinel-2 (7 kênh: R, G, B, NIR, NDVI, EVI, SAVI)
- **Model:** U-Net với ResNet34 encoder (pretrained ImageNet)
- **Output:** Binary mask cho điểm nóng hoa nở
- **Loss:** Combined (0.5×BCE + 0.5×Dice)

### Giai đoạn 2: Xác thực (Model 2)
- **Input:** Chuỗi thời gian môi trường (CO₂, nhiệt độ, độ ẩm, NDVI)
- **Algorithm:** Statistical validation với weighted scoring
- **Output:** Decision (ACCEPT/REJECT) + KQ score

---

## 📊 Workflow Chi tiết

```
┌─────────────────────────────────────────────────────────┐
│                   DATA ENGINEERING                       │
├─────────────────────────────────────────────────────────┤
│ 1. Tạo lưới 0.1×0.1° (WGS84)                           │
│ 2. Thu thập Sentinel-2 (2022-2025)                      │
│ 3. Tính VI: NDVI, EVI, SAVI, NDRE                      │
│ 4. Thu thập môi trường: CO₂, T, H, NDVI                │
│ 5. Tổng hợp không gian → lưới                           │
│ 6. Tổng hợp thời gian → median                          │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   MODEL 1: DETECTION                     │
├─────────────────────────────────────────────────────────┤
│ 1. Chia ảnh thành tiles 256×256                         │
│ 2. U-Net inference                                       │
│ 3. Threshold → binary mask                               │
│ 4. Morphology → contours                                 │
│ 5. Pixel → geo coords                                    │
│ 6. Output: Polygons                                      │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   MODEL 2: VALIDATION                    │
├─────────────────────────────────────────────────────────┤
│ 1. Polygon centroid → grid_cell_id                      │
│ 2. Lấy timeseries môi trường                            │
│ 3. Tính α (median), ε (CV), M (instability)            │
│ 4. Tính KQ score (weighted)                             │
│ 5. Compare threshold → ACCEPT/REJECT                    │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   OUTPUT: GEOJSON                        │
├─────────────────────────────────────────────────────────┤
│ Features: Validated hotspot polygons                    │
│ Properties:                                              │
│   - hotspot_id, species_name                            │
│   - grid_cell_id, kq_score, M                           │
│   - alpha_co2, alpha_temp, alpha_humidity, alpha_ndvi  │
└─────────────────────────────────────────────────────────┘
```

---

## 🔬 Model 2: Thuật toán Chi tiết

### Bước 1: Tính Alpha (α)
```
α_i = median(timeseries_i)  ∀i ∈ {CO₂, T, H, NDVI}
```

### Bước 2: Tính Epsilon (ε)
**Phương pháp CV (khuyến nghị):**
```
ε_i = std(timeseries_i) / mean(timeseries_i)
```

**Phương pháp gốc (tùy chọn):**
```
β_i = 2×max(timeseries_i) + min(timeseries_i)
ε_i = α_i × |β_i - α_i|
```

### Bước 3: Tính M (Instability Score)
```
M = Σ ε_i
```

### Bước 4: Tính KQ (Final Score)
```
total_weight = 1 - M
normalized_x_i = x_i / Σ(x_i)
final_x_i = normalized_x_i × total_weight
KQ = Σ (final_x_i × α_i)
```

### Bước 5: Decision
```
IF kq_min ≤ KQ ≤ kq_max:
    ACCEPT
ELSE:
    REJECT
```

---

## 📁 Cấu trúc Files Quan trọng

### 1. Code chính
```
src/
├── data/
│   ├── create_grid.py              # Tạo lưới
│   ├── sentinel2_processor.py      # Xử lý Sentinel-2
│   ├── environmental_processor.py  # Xử lý môi trường
│   └── dataset.py                  # PyTorch Dataset
├── models/
│   ├── model1_unet.py              # U-Net architecture
│   └── model2_validator.py         # Validation engine
└── utils/
    └── helpers.py                  # Utilities
```

### 2. Configs
```
configs/
├── training_config.yaml            # Config huấn luyện Model 1
└── species/
    ├── buckwheat.yaml              # Tam giác mạch
    ├── lotus.yaml                  # Sen
    └── cherry_blossom.yaml         # Anh đào
```

### 3. Pipeline chính
```
run_pipeline.py                     # Script end-to-end
```

---

## ⚙️ Tham số Kỹ thuật

### Model 1 (U-Net)
| Tham số | Giá trị | Mô tả |
|---------|---------|-------|
| Input channels | 7 | R,G,B,NIR,NDVI,EVI,SAVI |
| Image size | 256×256 | Kích thước tile |
| Encoder | ResNet34 | Pretrained ImageNet |
| Batch size | 16 | Training batch |
| Learning rate | 1e-4 | Initial LR |
| Optimizer | AdamW | Weight decay 0.01 |
| Loss | BCE+Dice | 0.5:0.5 ratio |
| Epochs | 100 | Max epochs |

### Model 2 (Validator)
| Tham số | Loài | CO₂ | Temp | Humidity | NDVI | KQ Min |
|---------|------|-----|------|----------|------|--------|
| Buckwheat | 🌾 | 0.15 | 0.40 | 0.25 | 0.20 | 0.60 |
| Lotus | 🪷 | 0.10 | 0.20 | 0.60 | 0.10 | 0.75 |
| Cherry | 🌸 | 0.10 | 0.55 | 0.25 | 0.10 | 0.55 |

---

## 🎯 Metrics Đánh giá

### Model 1
- **IoU (Intersection over Union):** Đo độ chồng lấn giữa prediction và ground truth
- **Dice Coefficient:** 2×TP / (2×TP + FP + FN)
- **Precision:** TP / (TP + FP)
- **Recall:** TP / (TP + FN)
- **Cross-validation reporting:** Báo cáo mean ± std across k folds để phản ánh uncertainty tốt hơn trong bối cảnh dữ liệu nhỏ

| Metric | Reporting format | Interpretation |
|--------|------------------|----------------|
| IoU | mean ± std across folds | Fold-level generalization estimate |
| Dice | mean ± std across folds | Fold-level overlap stability |
| F1 | mean ± std across folds | Same as Dice for binary segmentation |

*Ghi chú: sau khi chuyển sang k-fold cross-validation, uncertainty được diễn giải bằng biến thiên giữa các fold thay vì bootstrap trên một validation split rất nhỏ.*

### Model 2
- **Acceptance Rate:** % điểm nóng được accept
- **KQ Score Distribution:** Phân phối điểm KQ
- **M Score (Instability):** Độ bất ổn môi trường

---

## 🚀 Cách Sử dụng Nhanh

### 1. Tạo lưới
```powershell
python src/data/create_grid.py --bounds "22.0,104.5,23.5,106.0" --output data/grid/master_grid.geojson
```

### 2. Huấn luyện Model 1 (nếu có dữ liệu)
```powershell
python src/models/train_model1.py --config configs/training_config.yaml
```

### 3. Chạy pipeline hoàn chỉnh
```powershell
python run_pipeline.py `
    --model1 models/pretrained/model.pt `
    --species-config configs/species/buckwheat.yaml `
    --grid data/grid/master_grid.geojson `
    --env-data data/processed/unified_dataset.parquet `
    --image data/sentinel2/composite.tif `
    --output outputs/geojson/hotspots.geojson
```

---

## 🔍 Điểm Đổi mới

### 1. **Multi-channel Input**
- Sử dụng 7 kênh thay vì 3 (RGB)
- Bao gồm NIR và các VI đã tính toán
- Tăng khả năng phân biệt thảm thực vật

### 2. **CV-based Epsilon**
- Thay công thức gốc bằng Coefficient of Variation
- Chuẩn hóa theo đơn vị
- So sánh được giữa các biến khác nhau

### 3. **Stability Filter (M Score)**
- Công thức: total_weight = 1 - M
- Tự động penalize vùng bất ổn
- Chỉ accept vùng có điều kiện ổn định

### 4. **Species-specific Weights**
- Mỗi loài hoa có config riêng
- Linh hoạt thêm loài mới
- Có thể optimize tự động

---

## 📈 Performance Expectations

### Throughput
- **Tiling:** ~100 tiles/second
- **Model 1 inference:** ~50 tiles/second (GPU)
- **Model 2 validation:** ~1000 cells/second (CPU)

### Accuracy (ước tính)
- **Model 1 IoU:** 0.70 - 0.85 (tùy training data)
- **Model 2 Precision:** 0.80 - 0.90 (sau hiệu chỉnh)
- **End-to-end Precision:** 0.65 - 0.75

---

## 💡 Khuyến nghị Triển khai

### Môi trường Production
1. **Containerization:** Docker + Docker Compose
2. **Orchestration:** Kubernetes cho scaling
3. **Storage:** S3/GCS cho rasters, PostgreSQL/PostGIS cho vectors
4. **API:** FastAPI cho REST endpoints
5. **Monitoring:** Prometheus + Grafana

### Optimization
1. **Model 1:** TorchScript/ONNX export, TensorRT
2. **Data:** Cloud-Optimized GeoTIFF (COG), Zarr
3. **Parallel:** Dask/Ray cho distributed processing
4. **Caching:** Redis cho metadata

---

## 📞 Support & Maintenance

### Logging
- All operations logged với timestamps
- Error tracking với stack traces
- Performance metrics recorded

### Versioning
- Model versions tracked
- Config versions in git
- Data versions with DVC (optional)

---

**Tài liệu:** [README.md](README.md) | [GUIDE.md](GUIDE.md)  
**License:** MIT  
**Version:** 1.0.0  
**Last Update:** October 2025
