# 🔬 Model 2 (Environmental Validator) - Quick Start Guide

Model 2 là công thức toán học **xác thực điểm nóng** dựa trên điều kiện môi trường (CO₂, nhiệt độ, độ ẩm, NDVI).

---

## 📊 Data Requirements

Model 2 cần **time-series data** cho mỗi grid cell:
- ✅ `median_co2`: CO₂ concentration (ppm)
- ✅ `median_temperature`: Temperature (°C)
- ✅ `median_humidity`: Humidity (%)
- ✅ `median_ndvi`: Vegetation index

---

## 🚀 Quick Start Workflow

### **STEP 1: Prepare Environmental Data**

Hiện tại có `unified_dataset.parquet` với alpha/epsilon values cho 225 grid cells. Cần convert sang time-series format:

```powershell
# Tạo synthetic time-series (30 time steps per grid cell)
python scripts/prepare_model2_data.py `
    --input data/processed/unified_dataset.parquet `
    --output data/processed/environmental_timeseries.parquet `
    --timesteps 30 `
    --noise 0.1
```

**Output:**
- `environmental_timeseries.parquet`: 6,750 records (225 cells × 30 timesteps)
- Columns: `grid_cell_id`, `timestamp`, `median_co2`, `median_temperature`, `median_humidity`, `median_ndvi`

---

### **STEP 2: Test Model 2 Validation**

Test với 1 grid cell:

```powershell
# Test single grid cell
python src/models/model2_validator.py `
    --species-config configs/species/buckwheat.yaml `
    --env-data data/processed/environmental_timeseries.parquet `
    --grid-id grid_0_0 `
    --use-cv
```

**Output Example:**
```
=== Kết quả Xác thực ===
Grid Cell ID: grid_0_0
Species: Buckwheat (Tam giác mạch)

Alpha values:
  co2: 414.5000
  temperature: 19.5000
  humidity: 75.0000
  ndvi: 0.6000

Epsilon values:
  co2: 0.0050
  temperature: 0.0030
  humidity: 0.0040
  ndvi: 0.0025

M (instability): 0.0145
KQ (final score): 18.5234
Threshold: [15, 25]

>>> DECISION: ACCEPT (within_threshold) <<<
```

---

### **STEP 3: Run Batch Validation**

Validate tất cả grid cells và analyze performance:

```powershell
# Run validation on all grid cells
python scripts/test_model2.py `
    --species-config configs/species/buckwheat.yaml `
    --env-data data/processed/environmental_timeseries.parquet `
    --use-cv `
    --output-csv outputs/model2_validation_results.csv `
    --plot
```

**Output:**
- ✅ CSV with validation results for all 225 grid cells
- ✅ Visualization plots (score distribution, decisions)
- ✅ Performance statistics

---

## 📐 Model 2 Công Thức

### **Bước 1: Tính α (Alpha) - Median**
```
α_i = median(timeseries_i)
```

### **Bước 2: Tính ε (Epsilon) - Coefficient of Variation**
```
ε_i = std(timeseries_i) / mean(timeseries_i)
```

### **Bước 3: Tính M (Instability Score)**
```
M = Σ ε_i  (sum of all epsilons)
```

### **Bước 4: Tính Total Weight**
```
total_weight = 1 - M
```

**⚠️ Nếu M ≥ 1 → Reject (quá không ổn định)**

### **Bước 5: Chuẩn hóa Weights**
```
normalized_weight_i = x_i / Σ(x_i)
final_weight_i = normalized_weight_i × total_weight
```

### **Bước 6: Tính KQ (Final Score)**
```
KQ = Σ (final_weight_i × α_i)
```

### **Bước 7: Decision**
```
if kq_min ≤ KQ ≤ kq_max:
    ACCEPT
else:
    REJECT
```

---

## ⚙️ Species Configuration

File `configs/species/buckwheat.yaml`:

```yaml
species_name: "Buckwheat (Tam giác mạch)"

# Trọng số cho từng biến (sum = 1.0)
weights:
  co2: 0.2
  temperature: 0.3
  humidity: 0.2
  ndvi: 0.3

# Ngưỡng KQ score
threshold:
  kq_min: 15    # Minimum acceptable score
  kq_max: 25    # Maximum acceptable score

# Bloom season
bloom_season:
  start_month: 10  # October
  end_month: 11    # November
```

**Tùy chỉnh weights** dựa trên tầm quan trọng của từng biến cho loài hoa cụ thể.

---

## 📊 Expected Results

### Sample Statistics
```
=== Kết quả Xác thực ===
Tổng số ô: 225
Chấp nhận: 180 (80.0%)
Từ chối: 45 (20.0%)

KQ Score Statistics:
  Mean: 19.2345
  Std: 2.1234
  Min: 12.5678
  Max: 26.7890
```

### Decision Breakdown
- **ACCEPT**: Grid cells với KQ trong ngưỡng
- **REJECT** reasons:
  - `below_min_threshold`: KQ < 15
  - `above_max_threshold`: KQ > 25
  - `M_score_too_high`: M ≥ 1 (quá không ổn định)
  - `no_data`: Không có dữ liệu

---

## 🔍 Interpretation

### **Good Validation (ACCEPT)**
```
M = 0.015 (low instability)
KQ = 19.5 (trong ngưỡng [15, 25])
→ Điều kiện môi trường ổn định và phù hợp
```

### **Poor Validation (REJECT)**
```
M = 0.950 (high instability)
KQ = 8.2 (below threshold)
→ Điều kiện môi trường không ổn định hoặc không phù hợp
```

---

## 🎯 Integration with Model 1

Sau khi có cả 2 models:

```powershell
# Run full pipeline
python run_pipeline.py `
    --model1 models/checkpoints/best.pt `
    --species-config configs/species/buckwheat.yaml `
    --grid data/grid/master_grid.geojson `
    --env-data data/processed/environmental_timeseries.parquet `
    --image data/processed/training/raw_composites/ha_giang_small_test_7ch.tif `
    --output outputs/geojson/hotspots_final.geojson
```

**Workflow:**
1. **Model 1** phát hiện hotspots từ satellite imagery
2. **Model 2** xác thực hotspots dựa trên environmental conditions
3. **Output**: Chỉ giữ lại hotspots được CẢ 2 models chấp nhận

---

## 📈 Performance Tuning

### Adjust Thresholds
Edit `configs/species/buckwheat.yaml`:
```yaml
threshold:
  kq_min: 12    # Lỏng hơn → nhiều ACCEPT hơn
  kq_max: 28
```

### Adjust Weights
Tăng trọng số cho biến quan trọng nhất:
```yaml
weights:
  co2: 0.15
  temperature: 0.35  # Tăng temperature importance
  humidity: 0.20
  ndvi: 0.30
```

### Use Different Epsilon Method
```powershell
# Không dùng CV (dùng công thức gốc)
python scripts/test_model2.py --env-data ... # không có --use-cv
```

---

## 🐛 Troubleshooting

### Lỗi: Missing columns
```
ValueError: Missing required columns: ['median_co2', ...]
```
**Fix**: Run `prepare_model2_data.py` để tạo time-series data.

### Lỗi: No data for grid cell
```
decision: REJECT, reason: no_data
```
**Fix**: Đảm bảo grid_cell_id match giữa environmental data và grid.

### Lỗi: All cells rejected
```
Chấp nhận: 0 (0.0%)
```
**Fix**: Kiểm tra và điều chỉnh `threshold` trong species config.

---

## 📝 Summary

**TL;DR:**
```powershell
# 1. Prepare data
python scripts/prepare_model2_data.py

# 2. Test validation
python scripts/test_model2.py --use-cv --plot

# 3. Run full pipeline
python run_pipeline.py --model1 models/checkpoints/best.pt ...
```

Model 2 là **công thức toán học đơn giản** nhưng hiệu quả để lọc false positives từ Model 1! 🎯
