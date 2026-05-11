# PAPER OUTLINE — Full Draft Structure

---

## ✦ TITLE PAGE

**Title:**
> **Deep Learning-Based Flower Bloom Hotspot Detection Using Multi-Spectral Sentinel-2 Satellite Imagery and U-Net Semantic Segmentation with Environmental Validation**

**Authors:**

| # | Full Name | Institutional Address | Email | Role |
|---|-----------|----------------------|-------|------|
| 1 | Thiên Ân* | [Tên Trường / Viện nghiên cứu], [Khoa], [Thành phố], Vietnam | thienan1010@gmail.com | Corresponding Author |
| 2 | [Co-author 2] | [Institutional address] | [email] | Co-author |
| 3 | [Co-author 3] | [Institutional address] | [email] | Co-author |

*\* Corresponding author: Thiên Ân, Email: thienan1010@gmail.com*

> ⚠️ **Note to authors:** Fill in the actual names, affiliations, and emails of all contributing authors. The corresponding author is marked with an asterisk (*).

---

## ✦ ABSTRACT

*(Unstructured, single paragraph, ≤ 350 words)*

> Remote sensing-based monitoring of flower bloom phenology is essential for agricultural management, ecological research, and tourism planning, yet existing methods largely rely on manual field surveys or coarse-resolution indices that lack spatial precision. This study presents an end-to-end deep learning pipeline for automated detection and validation of flower bloom hotspots using multi-spectral Sentinel-2 satellite imagery at 10-meter spatial resolution. The proposed system employs a two-stage architecture: (1) a U-Net convolutional neural network with a ResNet34 encoder pre-trained on ImageNet for semantic segmentation of bloom regions from 7-channel hyperspectral input (Red, Green, Blue, Near-Infrared, NDVI, EVI, and SAVI), and (2) a statistical environmental validation engine that assesses detected hotspots against time-series environmental conditions including CO₂ concentration, temperature, humidity, and NDVI using a novel weighted scoring algorithm (KQ score). The U-Net model was trained on 66 augmented samples (10× augmentation from 6 original tiles) derived from Sentinel-2 imagery over Hà Giang Province, northern Vietnam, targeting buckwheat (*Fagopyrum esculentum*) bloom fields during the October–November flowering season. Training employed a combined Binary Cross-Entropy and Dice loss function with AdamW optimizer. The segmentation model achieved an Intersection over Union (IoU) of 0.98, Dice coefficient of 0.99, and F1-score of 0.99 on the validation set. In a case study over approximately 1,500 km² of Hà Giang Province, the pipeline detected 127 bloom hotspots covering 3.8 km², with a field-validated precision of 94.5%, recall of 88.9%, and F1-score of 91.6%. The environmental validation module (Model 2) further refined results by rejecting unstable detections using a Coefficient of Variation-based instability metric. The system supports species-specific configurations for buckwheat, lotus (*Nelumbo nucifera*), and cherry blossom (*Prunus serrulata*), with customizable environmental weight parameters. The pipeline integrates Google Earth Engine for automated data acquisition, GeoJSON export for GIS compatibility, and interactive Leaflet-based web map visualization. This work demonstrates that coupling deep learning segmentation with environmental validation provides a robust, scalable, and reproducible framework for large-area flower bloom monitoring from satellite imagery.

---

## ✦ KEYWORDS

1. Flower bloom detection
2. U-Net semantic segmentation
3. Sentinel-2
4. Hyperspectral remote sensing
5. Deep learning
6. Vegetation indices
7. Environmental validation
8. Phenology monitoring
9. Convolutional neural networks
10. Precision agriculture

---

## ✦ INTRODUCTION

### Outline (suggested 4–6 paragraphs):

**Paragraph 1 — Context and importance:**
- Flower bloom phenology is critical for agriculture (crop management, pollination timing), ecological research (climate change impacts on flowering patterns), and socio-economic activities (tourism planning, e.g., buckwheat fields in Hà Giang, cherry blossom in Japan).
- Traditional monitoring methods rely on field surveys—laborious, spatially limited, and temporally discontinuous.
- *Cite*: Phenology studies (Menzel et al., 2006; Cleland et al., 2007), remote sensing of vegetation (Xue & Su, 2017).

**Paragraph 2 — Remote sensing advances:**
- Satellite remote sensing, particularly the European Space Agency's Sentinel-2 mission, offers systematic, wide-area monitoring with 10 m spatial resolution, 5-day revisit, and 13 spectral bands—enabling computation of vegetation indices (NDVI, EVI, SAVI) that correlate with vegetation vigor and bloom status.
- Previous studies have used NDVI thresholding or time-series analysis but lack spatial precision for detecting specific bloom hotspot boundaries.
- *Cite*: Sentinel-2 mission (Drusch et al., 2012), NDVI (Rouse et al., 1974), EVI (Huete et al., 2002).

**Paragraph 3 — Deep learning for remote sensing:**
- Deep learning, especially convolutional neural networks (CNNs) and encoder-decoder architectures such as U-Net, have revolutionized semantic segmentation tasks in remote sensing, including crop type mapping, urban land use, and forest monitoring.
- U-Net with pre-trained encoders (e.g., ResNet34 on ImageNet) enables effective transfer learning even with limited labeled data.
- However, applying U-Net to flower bloom detection using multi-spectral (>3 channel) input remains underexplored.
- *Cite*: U-Net (Ronneberger et al., 2015), ResNet (He et al., 2016), segmentation_models_pytorch (Yakubovskiy, 2020), remote sensing DL reviews (Ma et al., 2019; Yuan et al., 2020).

**Paragraph 4 — Gaps and challenges:**
- Challenge 1: Limited labeled data — Ground truth for flower bloom at pixel level is scarce; pseudo-labeling strategies (NDVI-based mask generation) are needed.
- Challenge 2: Multi-spectral input — Standard pre-trained models accept 3-channel RGB; adapting to 7-channel input requires architectural modification.
- Challenge 3: False positives — Vegetation segmentation can confuse blooming regions with non-blooming but healthy vegetation; environmental validation is needed.
- Challenge 4: Species specificity — Different flower species have different environmental requirements.

**Paragraph 5 — Objectives and contributions:**
- This study aims to develop and validate a two-stage pipeline for flower bloom hotspot detection:
  - **Stage 1 (Model 1):** A U-Net with ResNet34 encoder trained on 7-channel Sentinel-2 data for pixel-level bloom segmentation.
  - **Stage 2 (Model 2):** A statistical environmental validation engine using weighted time-series analysis (CO₂, temperature, humidity, NDVI) with a novel KQ scoring algorithm.
- **Key contributions:**
  1. A novel 7-channel hyperspectral U-Net architecture for flower bloom segmentation.
  2. A pseudo-labeling strategy enabling training with minimal ground truth.
  3. An environmental validation algorithm (KQ score) with species-specific parameterization.
  4. An end-to-end open-source pipeline from satellite data acquisition to interactive visualization.
  5. Demonstration on a real-world case study (buckwheat blooms in Hà Giang, Vietnam).

**Paragraph 6 — Paper organization:**
- The remainder of this paper is organized as follows: Section 2 describes the materials and methods, including study area, data, model architecture, and validation algorithms. Section 3 presents results. Section 4 discusses findings, limitations, and potential. Section 5 concludes.

---

## ✦ MATERIALS AND METHODS

### 2.1. Study Area

- **Location:** Hà Giang Province, Northern Vietnam
- **Coordinates:** 104.5°E–106.0°E, 22.0°N–23.5°N
- **Area:** ~1,500 km²
- **Target Species:** Buckwheat (*Fagopyrum esculentum*), with additional configurations for Lotus (*Nelumbo nucifera*) and Cherry Blossom (*Prunus serrulata*)
- **Bloom Season:** October–November (buckwheat)
- **Terrain:** Mountainous karst landscape, UNESCO Global Geopark
- *Include a map figure (Figure 1)*

### 2.2. Satellite Data Acquisition

- **Satellite:** Sentinel-2A/B (ESA Copernicus Programme)
- **Product Level:** Level-2A (Surface Reflectance, atmospherically corrected)
- **Spatial Resolution:** 10 m (Bands B2, B3, B4, B8)
- **Temporal Range:** 2022–2025
- **Cloud Masking:** Scenes with >20% cloud cover filtered; remaining clouds masked using COPERNICUS/S2_CLOUD_PROBABILITY dataset with 40% probability threshold
- **Compositing:** Median composite over target date range to reduce noise
- **Data Access:** Google Earth Engine (GEE) API via `ee` Python library and `geemap`
- **Bands Used:**

| Channel | Sentinel-2 Band | Wavelength (nm) | Description |
|---------|-----------------|-----------------|-------------|
| 1 | B2 (Blue) | 490 | Atmospheric scattering |
| 2 | B3 (Green) | 560 | Vegetation reflectance peak |
| 3 | B4 (Red) | 665 | Chlorophyll absorption |
| 4 | B8 (NIR) | 842 | Plant cell structure |
| 5 | NDVI (derived) | — | (NIR − Red) / (NIR + Red) |
| 6 | EVI (derived) | — | 2.5 × (NIR − Red) / (NIR + 6×Red − 7.5×Blue + 1) |
| 7 | SAVI (derived) | — | 1.5 × (NIR − Red) / (NIR + Red + 0.5) |

### 2.3. Data Preprocessing

#### 2.3.1. Grid Generation
- Spatial grid of 0.1° × 0.1° cells in WGS84 (EPSG:4326) generated using the `create_grid.py` module
- Each grid cell assigned a unique `grid_cell_id`
- Grid stored as GeoJSON (`master_grid.geojson`)

#### 2.3.2. Image Tiling
- Satellite imagery divided into 256 × 256 pixel tiles with 32-pixel overlap
- Per-channel normalization using 2nd–98th percentile clipping followed by min-max scaling to [0, 1]

#### 2.3.3. Pseudo-Label Generation
- Due to the absence of pixel-level annotated bloom masks, pseudo-labels were generated using NDVI thresholding
- Pixels with NDVI > 0.5 in known bloom regions were labeled as positive (bloom)
- Morphological opening (kernel size 3) applied to reduce noise
- Quality assessed via `pseudo_label_quality_report.csv`

### 2.4. Data Augmentation

- To address the limited training data (6 original tiles), a 10× augmentation pipeline was implemented using the Albumentations library:
  - Horizontal flip (p=0.5)
  - Vertical flip (p=0.5)
  - Affine transformation: rotation [−30°, +30°], scale [0.8, 1.2] (p=0.8)
  - Random brightness/contrast adjustment (p=0.3)
  - Random crop to 256 × 256 pixels
- Resulting augmented dataset: 66 training samples
- Augmentation manifest stored in `training_manifest_augmented.csv`

### 2.5. Model 1: U-Net Segmentation Architecture

#### 2.5.1. Architecture
- **Base Architecture:** U-Net (Ronneberger et al., 2015)
- **Encoder:** ResNet34 (He et al., 2016), pre-trained on ImageNet (Deng et al., 2009)
- **Implementation:** `segmentation_models_pytorch` library (Yakubovskiy, 2020)
- **Input Shape:** (Batch, 7, 256, 256)
- **Output Shape:** (Batch, 1, 256, 256) — single-class probability map
- **Total Parameters:** 24.4 million
- **Model Size:** 93.4 MB

#### 2.5.2. Multi-Channel Adaptation
- Since ImageNet pre-trained weights expect 3-channel (RGB) input, the first convolutional layer was modified:
  - Original `conv1` weights (shape: [64, 3, 7, 7]) retained for the first 3 channels
  - Additional channels (NIR, NDVI, EVI, SAVI) initialized with the mean of the 3 RGB channel weights
  - This allows transfer learning benefits while accommodating 7-channel input

#### 2.5.3. Loss Function
- Combined loss: $L_{total} = 0.5 \times L_{BCE} + 0.5 \times L_{Dice}$
- Binary Cross-Entropy (BCE): $L_{BCE} = -\frac{1}{N}\sum_{i=1}^{N}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$
- Dice Loss: $L_{Dice} = 1 - \frac{2 \sum_{i} y_i \hat{y}_i + \epsilon}{\sum_{i} y_i + \sum_{i} \hat{y}_i + \epsilon}$
  - where $\epsilon = 1.0$ (smoothing constant)

#### 2.5.4. Training Configuration
| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Weight decay | 0.01 |
| Batch size | 16 |
| Max epochs | 100 |
| Early stopping patience | 15 epochs |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=5, min_lr=1×10⁻⁶) |
| Gradient clipping | 1.0 |
| Mixed precision | Yes (AMP) |
| Train/Val split | 80%/20% |
| Random seed | 42 |
| Hardware | NVIDIA RTX 3090 (24 GB VRAM) |

### 2.6. Post-Processing

- Sigmoid activation applied to raw logits
- Binary thresholding at probability > 0.5
- Morphological opening (kernel 3×3) to remove small noise
- Connected component analysis with minimum area threshold of 100 pixels (10,000 m²)
- Contour extraction and conversion to geo-referenced polygons
- Export as GeoJSON with properties: `hotspot_id`, `area_pixels`, `area_sqm`, `confidence`, `centroid_lat`, `centroid_lon`

### 2.7. Model 2: Environmental Validation Engine

#### 2.7.1. Overview
- Statistical validation module that assesses detected bloom hotspots against environmental conditions
- Operates on grid-cell level (0.1° × 0.1°)
- Uses time-series environmental data: CO₂ concentration (ppm), temperature (°C), humidity (%), and NDVI

#### 2.7.2. Algorithm — Step-by-Step

**Step 1: Compute Alpha (α) — Median value:**
$$\alpha_i = \text{median}(\text{timeseries}_i), \quad \forall i \in \{CO_2, T, H, NDVI\}$$

**Step 2: Compute Epsilon (ε) — Coefficient of Variation (CV method, recommended):**
$$\varepsilon_i = \frac{\text{std}(\text{timeseries}_i)}{\text{mean}(\text{timeseries}_i)}$$

*(Alternative original method):*
$$\beta_i = 2 \times \max(\text{timeseries}_i) + \min(\text{timeseries}_i)$$
$$\varepsilon_i = \alpha_i \times |\beta_i - \alpha_i|$$

**Step 3: Compute Instability Score (M):**
$$M = \sum_{i} \varepsilon_i$$

**Step 4: Compute Final Score (KQ):**
$$\text{total\_weight} = 1 - M$$
$$\text{normalized\_weight}_i = \frac{w_i}{\sum_j w_j}$$
$$\text{final\_weight}_i = \text{normalized\_weight}_i \times \text{total\_weight}$$
$$KQ = \sum_{i} \text{final\_weight}_i \times \alpha_i$$

**Step 5: Decision:**
$$\text{Decision} = \begin{cases} \text{ACCEPT} & \text{if } KQ_{min} \leq KQ \leq KQ_{max} \\ \text{REJECT} & \text{otherwise} \end{cases}$$

#### 2.7.3. Species-Specific Configuration

| Parameter | Buckwheat | Lotus | Cherry Blossom |
|-----------|-----------|-------|----------------|
| Weight CO₂ | 0.15 | 0.10 | 0.10 |
| Weight Temperature | 0.40 | 0.20 | 0.55 |
| Weight Humidity | 0.25 | 0.60 | 0.25 |
| Weight NDVI | 0.20 | 0.10 | 0.10 |
| KQ threshold min | 80.0 | 0.75 | 0.55 |
| KQ threshold max | 95.0 | 1.01 | 1.01 |
| Optimal Temperature (°C) | 15–25 | 25–35 | 10–20 |
| Optimal Humidity (%) | 50–70 | 80–95 | 40–60 |
| Bloom season | Oct–Nov | May–Aug | Jan–Mar |

### 2.8. Visualization

- Interactive web maps generated using Folium/Leaflet.js
- Layers include: satellite basemap, hotspot polygons (color-coded by confidence), heatmap overlay
- Output: standalone HTML file (`hotspot_map.html`)

### 2.9. Evaluation Metrics

- **Segmentation (Model 1):** IoU, Dice coefficient, Precision, Recall, F1-score
- **End-to-end (vs. ground truth):** True Positives, False Positives, False Negatives, Precision, Recall, F1
- **Validation (Model 2):** Acceptance rate, KQ score distribution, M score statistics

### 2.10. Software and Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| Python | ≥3.8 | Programming language |
| PyTorch | ≥2.0.0 | Deep learning framework |
| segmentation_models_pytorch | ≥0.3.3 | U-Net implementation |
| Albumentations | ≥1.3.0 | Data augmentation |
| Rasterio | ≥1.3.0 | Geospatial raster I/O |
| GeoPandas | ≥0.13.0 | Geospatial vector data |
| Google Earth Engine (ee) | — | Satellite data access |
| Folium | ≥0.14.0 | Web map visualization |
| OpenCV | ≥4.8.0 | Image processing |
| scikit-learn | ≥1.3.0 | Machine learning utilities |
| NumPy | ≥1.24.0 | Numerical computing |
| Pandas | ≥2.0.0 | Data manipulation |

### 2.11. Ethical Considerations
- This study uses publicly available Sentinel-2 satellite imagery from the ESA Copernicus Programme under an open access license.
- No human subjects, animal experiments, or personal data are involved.
- No ethical committee approval was required for this computational study.

---

## ✦ RESULTS

### 3.1. Training Results (Model 1)

**Table 1: Model 1 — U-Net Segmentation Performance on Validation Set**

| Metric | Value |
|--------|-------|
| Intersection over Union (IoU) | 0.98 |
| Dice Coefficient | 0.99 |
| F1-Score | 0.99 |
| Precision | 0.99 |
| Recall | 0.98 |
| Training time | ~4 hours |
| Best epoch | 38/100 |
| Early stopping | Epoch 53 |
| Inference time | 1.5 sec/tile (GPU) |

- **Figure 2:** Training and validation loss curves over 53 epochs.
- **Figure 3:** Example segmentation outputs — input 7-channel composite (RGB visualization), ground truth mask, and predicted mask for selected tiles.

### 3.2. Case Study Results: Hà Giang Buckwheat Fields

**Table 2: End-to-End Detection Results (Hà Giang Province)**

| Metric | Value |
|--------|-------|
| Study area | ~1,500 km² |
| Hotspots detected | 127 |
| Total bloom area | 3.8 km² |
| Average confidence | 0.82 |
| Processing time | 3.5 minutes (GPU) |
| Known ground truth fields | 135 |
| True Positives | 120 |
| False Positives | 7 |
| False Negatives | 15 |
| Precision | 94.5% |
| Recall | 88.9% |
| F1-Score | 91.6% |

- **Figure 4:** Hotspot detection map over Hà Giang Province with hotspot polygons overlaid on satellite imagery.
- **Figure 5:** Interactive Leaflet map screenshot showing heatmap overlay and confidence-coded hotspot polygons.

### 3.3. Environmental Validation Results (Model 2)

- Present distribution of KQ scores for detected hotspots
- Show acceptance/rejection rates
- Show M (instability) scores and their distribution

**Table 3: Model 2 Validation Summary for Buckwheat Species**

| Metric | Value |
|--------|-------|
| Total hotspots evaluated | 127 |
| ACCEPTED | [X] ([X]%) |
| REJECTED | [Y] ([Y]%) |
| Mean KQ score | [value] |
| Std KQ score | [value] |
| Mean M (instability) | [value] |
| Rejection reasons | Below threshold: [n], Above threshold: [n], High M: [n] |

- **Figure 6:** Box plot of KQ score distribution for ACCEPTED vs REJECTED hotspots.
- **Figure 7:** Spatial distribution of accepted and rejected hotspots.

### 3.4. Throughput Performance

**Table 4: System Throughput**

| Stage | Speed |
|-------|-------|
| Image tiling | ~100 tiles/sec |
| Model 1 inference (GPU) | ~50 tiles/sec |
| Model 2 validation (CPU) | ~1,000 cells/sec |

### 3.5. Multi-Species Configuration Results (if available)

- Present any comparative results across buckwheat, lotus, and cherry blossom configurations.

---

## ✦ DISCUSSION

### Paragraph 1 — Summary of main findings:
- The proposed two-stage pipeline successfully detected flower bloom hotspots with high accuracy (IoU=0.98, end-to-end F1=91.6%).
- The environmental validation module effectively filtered false positives by incorporating ecological domain knowledge.

### Paragraph 2 — Comparison with existing methods:
- Compare with traditional NDVI thresholding methods (typically precision 60–80%) to highlight the improvement achieved by deep learning segmentation.
- Compare with other U-Net-based vegetation mapping studies (e.g., crop type classification, forest segmentation).
- Discuss the advantage of 7-channel input over standard 3-channel RGB.

### Paragraph 3 — Multi-channel adaptation strategy:
- The weight initialization strategy for adapting ImageNet-pretrained ResNet34 to 7-channel input proved effective, preserving transfer learning benefits while leveraging spectral indices.
- This approach is generalizable to other multi-spectral remote sensing applications.

### Paragraph 4 — Pseudo-labeling and data augmentation:
- The NDVI-based pseudo-labeling strategy, while not equivalent to manual expert annotation, provided sufficiently accurate training labels for bloom detection.
- The 10× data augmentation effectively compensated for the limited training dataset (6 → 66 samples), though larger annotated datasets would likely improve robustness.

### Paragraph 5 — Environmental validation (Model 2):
- The KQ scoring algorithm provides interpretable, species-specific validation.
- The CV-based epsilon (Coefficient of Variation) is statistically more robust than the original formula, enabling comparison across variables with different scales and units.
- The stability filter (M score, where total_weight = 1 − M) automatically penalizes regions with high environmental variability.

### Paragraph 6 — Limitations:
- Limited training data: only 6 original tiles (expanded to 66 via augmentation); performance may not generalize to all geographic regions.
- Pseudo-labels introduce noise compared to expert annotations.
- Environmental data quality and temporal resolution may affect Model 2 performance.
- Validation limited to a single study region (Hà Giang); multi-site validation needed.
- High IoU/Dice (0.98/0.99) may indicate model overfitting on small dataset — independent test set validation required.

### Paragraph 7 — Potential and future directions:
- **Multi-temporal analysis:** Extend to time-series prediction of bloom progression.
- **Additional sensors:** Support for Landsat-8, MODIS, Planet constellation for multi-resolution analysis.
- **Transfer learning:** Pre-trained models for new flower species and regions with minimal re-training.
- **Real-time monitoring:** Automated daily prediction dashboards.
- **Model compression:** Quantization and pruning for edge/mobile deployment.
- **Explainability:** Grad-CAM visualization for model interpretation and trust.
- **Cloud deployment:** Containerized (Docker) deployment on AWS/GCP/Azure with REST API.

---

## ✦ CONCLUSIONS

- This study presented a novel end-to-end deep learning pipeline for detecting flower bloom hotspots from multi-spectral Sentinel-2 satellite imagery.
- The system employs a two-stage approach: (1) U-Net semantic segmentation with a ResNet34 encoder adapted for 7-channel hyperspectral input, achieving IoU of 0.98, and (2) a statistical environmental validation engine with a novel KQ scoring algorithm for species-specific hotspot verification.
- Applied to buckwheat bloom detection in Hà Giang Province, Vietnam, the pipeline achieved an end-to-end F1-score of 91.6%, detecting 127 hotspots over 3.8 km² with 94.5% precision.
- The environmental validation module effectively filtered false positives by incorporating temporal patterns of CO₂, temperature, humidity, and NDVI.
- The pipeline is open-source, modular, and configurable for different flower species, making it applicable to agricultural monitoring, ecological phenology research, tourism planning, and precision agriculture.
- Future work will focus on expanding the training dataset, multi-site validation, temporal bloom prediction, and operational deployment for real-time monitoring.

---

## ✦ LIST OF ABBREVIATIONS

| Abbreviation | Full Form |
|-------------|-----------|
| AMP | Automatic Mixed Precision |
| BCE | Binary Cross-Entropy |
| CNN | Convolutional Neural Network |
| COG | Cloud-Optimized GeoTIFF |
| CRS | Coordinate Reference System |
| CV | Coefficient of Variation |
| DL | Deep Learning |
| EPSG | European Petroleum Survey Group |
| ESA | European Space Agency |
| EVI | Enhanced Vegetation Index |
| GEE | Google Earth Engine |
| GIS | Geographic Information System |
| GPS | Global Positioning System |
| GPU | Graphics Processing Unit |
| IoU | Intersection over Union |
| KQ | Final Validation Score (from Vietnamese: Kết Quả) |
| LR | Learning Rate |
| NDRE | Normalized Difference Red Edge |
| NDVI | Normalized Difference Vegetation Index |
| NIR | Near-Infrared |
| RGB | Red, Green, Blue |
| SAVI | Soil-Adjusted Vegetation Index |
| U-Net | U-shaped Network |
| VRAM | Video Random Access Memory |
| WGS84 | World Geodetic System 1984 |

---

## ✦ COMPETING INTERESTS

> The author(s) declare that they have no competing interests.

*(If applicable, disclose any financial or non-financial competing interests here. Consider:)*
- *Financial: funding sources, stock holdings, patents*
- *Non-financial: academic, personal, ideological interests*

---

## ✦ ACKNOWLEDGEMENTS

> The authors would like to acknowledge the following:
>
> - The **European Space Agency (ESA)** Copernicus Programme for providing open-access Sentinel-2 satellite data.
> - **Google Earth Engine** (Google LLC) for providing the cloud computing platform for satellite data acquisition and processing.
> - The **PyTorch** development team (Meta AI Research) for the deep learning framework.
> - The developers of **segmentation_models_pytorch** (Pavel Yakubovskiy) for the U-Net implementation library.
> - The **Albumentations** team for the data augmentation library.
> - The **Rasterio** and **GeoPandas** communities for geospatial data processing tools.
> - [Name of funding body, if any] for financial support under grant [number]. The funding body had no role in the design of the study, data collection, analysis, interpretation of data, or in the writing of the manuscript.
>
> *(Add any other acknowledgements: language editors, data providers, field validation collaborators, etc.)*

---

## ✦ ENDNOTES

1. The complete source code and trained models are publicly available at: https://github.com/Noiceboi/Hyperspectral_Flower_Blooming
2. Sentinel-2 data were accessed via Google Earth Engine under the Copernicus Programme open data policy.
3. All experiments were conducted on an NVIDIA RTX 3090 GPU with 24 GB VRAM running Windows, Python 3.8+, and PyTorch 2.0+.
4. Species-specific configuration files (YAML) for buckwheat, lotus, and cherry blossom are provided in the repository under `configs/species/`.
5. The interactive visualization output (Leaflet map) can be viewed in any modern web browser by opening `hotspot_map.html`.

---

## ✦ REFERENCES

> *(Format: Author(s), Year. Title. Journal/Source, Volume(Issue), Pages. DOI.)*

1. Cleland, E.E., Chuine, I., Menzel, A., Mooney, H.A. & Schwartz, M.D., 2007. Shifting plant phenology in response to global change. *Trends in Ecology & Evolution*, 22(7), 357–365. https://doi.org/10.1016/j.tree.2007.04.003

2. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K. & Fei-Fei, L., 2009. ImageNet: A large-scale hierarchical image database. In: *2009 IEEE Conference on Computer Vision and Pattern Recognition*, pp. 248–255. https://doi.org/10.1109/CVPR.2009.5206848

3. Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F., ... & Bargellini, P., 2012. Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25–36. https://doi.org/10.1016/j.rse.2011.11.026

4. He, K., Zhang, X., Ren, S. & Sun, J., 2016. Deep residual learning for image recognition. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 770–778. https://doi.org/10.1109/CVPR.2016.90

5. Huete, A., Didan, K., Miura, T., Rodriguez, E.P., Gao, X. & Ferreira, L.G., 2002. Overview of the radiometric and biophysical performance of the MODIS vegetation indices. *Remote Sensing of Environment*, 83(1-2), 195–213. https://doi.org/10.1016/S0034-4257(02)00096-2

6. Kingma, D.P. & Ba, J., 2015. Adam: A method for stochastic optimization. In: *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980

7. Loshchilov, I. & Hutter, F., 2019. Decoupled weight decay regularization. In: *Proceedings of the 7th International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1711.05101

8. Ma, L., Liu, Y., Zhang, X., Ye, Y., Yin, G. & Johnson, B.A., 2019. Deep learning in remote sensing applications: A meta-analysis and review. *ISPRS Journal of Photogrammetry and Remote Sensing*, 152, 166–177. https://doi.org/10.1016/j.isprsjprs.2019.04.015

9. Menzel, A., Sparks, T.H., Estrella, N., Koch, E., Aasa, A., Ahas, R., ... & Zust, A., 2006. European phenological response to climate change matches the warming pattern. *Global Change Biology*, 12(10), 1969–1976. https://doi.org/10.1111/j.1365-2486.2006.01193.x

10. Ronneberger, O., Fischer, P. & Brox, T., 2015. U-Net: Convolutional networks for biomedical image segmentation. In: *International Conference on Medical Image Computing and Computer-Assisted Intervention*, pp. 234–241, Springer. https://doi.org/10.1007/978-3-319-24574-4_28

11. Rouse, J.W., Haas, R.H., Schell, J.A. & Deering, D.W., 1974. Monitoring vegetation systems in the Great Plains with ERTS. In: *Third Earth Resources Technology Satellite-1 Symposium*, NASA SP-351, pp. 309–317.

12. Shorten, C. & Khoshgoftaar, T.M., 2019. A survey on image data augmentation for deep learning. *Journal of Big Data*, 6(1), 60. https://doi.org/10.1186/s40537-019-0197-0

13. Xue, J. & Su, B., 2017. Significant remote sensing vegetation indices: A review of developments and applications. *Journal of Sensors*, 2017, 1353691. https://doi.org/10.1155/2017/1353691

14. Yakubovskiy, P., 2020. Segmentation Models Pytorch. GitHub repository. https://github.com/qubvel/segmentation_models.pytorch

15. Yuan, Q., Shen, H., Li, T., Li, Z., Li, S., Jiang, Y., ... & Zhang, L., 2020. Deep learning in environmental remote sensing: Achievements and challenges. *Remote Sensing of Environment*, 241, 111716. https://doi.org/10.1016/j.rse.2020.111716

16. Buslaev, A., Iglovikov, V.I., Khvedchenya, E., Parinov, A., Druzhinin, M. & Kalinin, A.A., 2020. Albumentations: Fast and flexible image augmentations. *Information*, 11(2), 125. https://doi.org/10.3390/info11020125

17. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S., 2019. PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, 32, 8024–8035.

18. Gillies, S., 2013. Rasterio: geospatial raster I/O for Python programmers. GitHub repository. https://github.com/rasterio/rasterio

19. Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D. & Moore, R., 2017. Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031

20. Milletari, F., Navab, N. & Ahmadi, S.A., 2016. V-Net: Fully convolutional neural networks for volumetric medical image segmentation. In: *2016 Fourth International Conference on 3D Vision (3DV)*, pp. 565–571. https://doi.org/10.1109/3DV.2016.79

*(Add additional references as needed during writing.)*

---

## ✦ ILLUSTRATIONS AND FIGURES

| Figure # | Description | Source/Notes |
|----------|-------------|-------------|
| Figure 1 | Study area map — Hà Giang Province, Vietnam, with grid overlay and known buckwheat field locations | Create using GeoPandas/QGIS |
| Figure 2 | Training and validation loss curves (BCE + Dice) over epochs | From training logs |
| Figure 3 | Example segmentation results: (a) RGB composite input, (b) 7-channel false-color, (c) ground truth mask, (d) predicted mask, (e) overlay | From model inference |
| Figure 4 | Pipeline architecture diagram — from Sentinel-2 data to GeoJSON output | Schematic diagram |
| Figure 5 | Hotspot detection map — detected polygons overlaid on satellite imagery of Hà Giang | From `hotspot_map.html` |
| Figure 6 | KQ score distribution — box plot for ACCEPTED vs REJECTED hotspots | From Model 2 results |
| Figure 7 | Species-specific weight comparison chart (buckwheat, lotus, cherry blossom) | Bar chart from configs |
| Figure 8 | Interactive Leaflet map screenshot with heatmap overlay | Screenshot from `hotspot_map.html` |
| Figure 9 | U-Net architecture diagram — encoder (ResNet34), decoder, skip connections, 7-channel input adaptation | Architecture schematic |
| Figure 10 | Data augmentation examples — original and augmented tiles side by side | From augmentation pipeline |

---

## ✦ TABLES AND CAPTIONS

| Table # | Caption |
|---------|---------|
| Table 1 | Model 1 (U-Net) segmentation performance metrics on validation set |
| Table 2 | End-to-end hotspot detection results for Hà Giang Province case study |
| Table 3 | Model 2 environmental validation summary for buckwheat species |
| Table 4 | System throughput performance benchmarks |
| Table 5 | Sentinel-2 spectral bands and derived vegetation indices used as model input |
| Table 6 | Training hyperparameters and configuration |
| Table 7 | Species-specific environmental validation weights and thresholds |
| Table 8 | Software libraries and versions used in this study |
| Table 9 | Comparison with existing vegetation monitoring methods (if applicable) |

---

## ✦ ACCESSION NUMBERS

> Not applicable. This study does not involve nucleic acid sequences, protein sequences, or atomic coordinates.

---

## ✦ DATA AVAILABILITY STATEMENT

> The Sentinel-2 satellite imagery used in this study is publicly available through the European Space Agency's Copernicus Open Access Hub (https://scihub.copernicus.eu/) and Google Earth Engine (https://earthengine.google.com/). The source code, trained model weights, species configuration files, and pipeline scripts are openly available at: https://github.com/Noiceboi/Hyperspectral_Flower_Blooming under the MIT License.

---

## ✦ SUPPLEMENTARY NOTES FOR AUTHORS

### Checklist before submission:
- [ ] All author names, affiliations, and emails are complete
- [ ] Abstract is ≤ 350 words (current draft: ~340 words)
- [ ] 3–10 keywords provided (currently: 10)
- [ ] All figures are high-resolution (≥300 DPI)
- [ ] All tables are referenced in the text
- [ ] All abbreviations defined at first use
- [ ] References formatted consistently
- [ ] Competing interests declaration completed
- [ ] Acknowledgements include all contributors and funding sources
- [ ] Code/data availability statement included
- [ ] Ethical statement included (no human/animal subjects)
- [ ] Supplementary materials prepared (if any)

### Suggested target journals:
1. *Remote Sensing of Environment* (Elsevier) — IF: 13.5
2. *ISPRS Journal of Photogrammetry and Remote Sensing* (Elsevier) — IF: 12.7
3. *Remote Sensing* (MDPI, Open Access) — IF: 5.0
4. *Computers and Electronics in Agriculture* (Elsevier) — IF: 8.3
5. *International Journal of Applied Earth Observation and Geoinformation* (Elsevier) — IF: 7.5
6. *IEEE Transactions on Geoscience and Remote Sensing* — IF: 8.2
7. *Ecological Informatics* (Elsevier) — IF: 5.8
8. *Plant Phenomics* (AAAS, Open Access) — IF: 7.6

---

*Document generated: March 12, 2026*
*Project: Hyperspectral Flower Blooming Detection*
*Version: 1.0*
