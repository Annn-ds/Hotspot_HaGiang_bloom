# 📊 Training Data Augmentation Guide

## Vấn đề
Hiện tại chỉ có **6 training samples** → Quá ít để train deep learning model hiệu quả.

## Giải pháp: 3 Options (có thể kết hợp)

---

## ✅ **Option 1: Data Augmentation (KHUYÊN DÙNG)**

Tăng từ **6 → 60-100+ samples** bằng geometric transformations.

### Cài đặt dependencies
```bash
pip install albumentations
```

### Chạy augmentation
```bash
# Tạo 10 augmented samples cho mỗi original sample
python scripts/augment_training_data.py --num-aug 10

# Output:
# - Original: 6 samples
# - Augmented: 66 samples (6 original + 60 augmented)
# - Manifest: data/processed/training/training_manifest_augmented.csv
```

### Augmentation techniques
- **Horizontal/Vertical Flip**: Tăng đa dạng về orientation
- **Rotation (90°, 180°, 270°)**: Tăng đa dạng về hướng
- **Small rotation + scale**: Simulate viewing angles
- **Random crop + resize**: Tăng đa dạng về scale
- **Elastic transform**: Simulate terrain deformation

### ✅ Ưu điểm
- ⚡ **NHANH**: 1-2 phút (không cần download)
- 📈 **Tăng 10x samples** ngay lập tức
- 🎯 **Phù hợp với satellite imagery** (geometric transforms)
- 💾 **Không tốn GEE quota**

### ⚠️ Lưu ý
- Chỉ dùng **geometric transforms** (flip, rotate, crop)
- KHÔNG dùng color augmentation (sẽ phá hỏng spectral info)

---

## 🌍 **Option 2: Download More Areas**

Tải thêm nhiều vùng địa lý khác nhau.

### Chạy script
```bash
# Download 5 vùng khác nhau (Ha Giang + Moc Chau)
python scripts/download_more_training_areas.py

# Output:
# - 5 areas × ~10-20 tiles/area = 50-100 samples
# - Manifest: data/processed/training/training_manifest_extended.csv
```

### ✅ Ưu điểm
- 🌍 **Đa dạng về địa lý** (khác terrain, climate, elevation)
- 🎯 **Data thật** (không phải augmented)
- 📊 **Generalization tốt hơn**

### ⚠️ Nhược điểm
- ⏰ **TỐN THỜI GIAN**: 30-60 phút (GEE export)
- 💾 **Tốn GEE quota**
- 🏷️ **Cần label thêm** (hoặc dùng pseudo-labels)

---

## 🤖 **Option 3: Synthetic Masks (Pseudo-Labels)**

Tự động tạo masks từ NDVI + spectral indices.

### Chạy script
```bash
# Generate synthetic masks với NDVI threshold
python scripts/generate_synthetic_masks.py --ndvi-threshold 0.3

# Điều chỉnh threshold nếu cần
python scripts/generate_synthetic_masks.py --ndvi-threshold 0.25  # Lỏng hơn
python scripts/generate_synthetic_masks.py --ndvi-threshold 0.35  # Nghiêm hơn
```

### ✅ Ưu điểm
- ⚡ **CỰC NHANH**: <1 phút
- 🏷️ **Không cần manual labeling**
- 🎯 **Phù hợp cho bootstrap training**

### ⚠️ Nhược điểm
- 🎯 **Chất lượng không hoàn hảo** (chỉ dựa vào NDVI)
- 🔍 **Cần manual review** để refine
- 🌱 **Có thể miss small plants**

---

## 🚀 **WORKFLOW KHUYÊN DÙNG**

### 🎯 Phương án tối ưu (kết hợp cả 3):

```bash
# STEP 1: Generate synthetic masks cho 6 samples hiện tại
python scripts/generate_synthetic_masks.py --ndvi-threshold 0.3

# STEP 2: Augment data (6 → 66 samples)
python scripts/augment_training_data.py --num-aug 10

# STEP 3 (Optional): Download more areas nếu cần
python scripts/download_more_training_areas.py

# STEP 4: Train Model 1
python scripts/train_model1.py --manifest data/processed/training/training_manifest_augmented.csv
```

### 📊 Kết quả mong đợi:
- **Original**: 6 samples (manual masks)
- **Synthetic masks**: 6 samples (NDVI-based)
- **Augmented**: 66 samples (6 original × 11)
- **Extended** (optional): +50-100 samples

**TỔNG: ~70-170 samples** (đủ để train model baseline)

---

## 📈 **Chiến lược tăng dần**

### Phase 1: Quick Start (66 samples)
```bash
python scripts/generate_synthetic_masks.py
python scripts/augment_training_data.py --num-aug 10
```
→ Train model baseline → Đánh giá

### Phase 2: Expand (120-170 samples)
```bash
python scripts/download_more_training_areas.py
python scripts/generate_synthetic_masks.py --manifest data/processed/training/training_manifest_extended.csv
python scripts/augment_training_data.py --manifest data/processed/training/training_manifest_extended.csv --num-aug 5
```
→ Retrain model → Đánh giá improvement

### Phase 3: Refine (Optional)
- Manual review augmented masks
- Adjust NDVI thresholds
- Add more geographic areas
- Increase augmentation diversity

---

## 🔍 **Quality Check**

### Visualize augmented samples
```python
import cv2
import rasterio
import matplotlib.pyplot as plt

# Load augmented sample
image_path = "data/processed/training/images_augmented/ha_giang_small_test_0000_aug01.tif"
mask_path = "data/processed/training/masks_augmented/ha_giang_small_test_0000_aug01.png"

with rasterio.open(image_path) as src:
    image = src.read([3, 2, 1])  # RGB (NIR, Red, Green)
    image = np.transpose(image, (1, 2, 0))

mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(image)
axes[0].set_title('Augmented Image')
axes[1].imshow(mask, cmap='gray')
axes[1].set_title('Augmented Mask')
plt.show()
```

---

## 📝 Monitoring

### Check dataset statistics
```python
import pandas as pd

# Original
df_orig = pd.read_csv('data/processed/training/training_manifest.csv')
print(f"Original: {len(df_orig)} samples")

# Augmented
df_aug = pd.read_csv('data/processed/training/training_manifest_augmented.csv')
print(f"Augmented: {len(df_aug)} samples")
print(f"Increase: {len(df_aug) / len(df_orig):.1f}x")

# Check for duplicates
print(f"Unique images: {df_aug['image_path'].nunique()}")
```

---

## ⚠️ Important Notes

1. **Không over-augment**: 10-15 augmentations/sample là đủ
2. **Balance dataset**: Đảm bảo tỉ lệ positive/negative samples hợp lý
3. **Validation set**: KHÔNG augment validation set (dùng original data)
4. **Spectral integrity**: Giữ nguyên spectral values (không dùng color aug)

---

## 🎯 Kết luận

**TL;DR:**
- **Quick fix**: Augmentation (66 samples trong 2 phút)
- **Long term**: Download more areas + Augmentation (120-170 samples)
- **Bootstrap**: Synthetic masks + Augmentation + Active learning

Chọn phương án phù hợp với **timeline** và **resources** của bạn! 🚀
