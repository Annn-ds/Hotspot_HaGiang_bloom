"""
Google Earth Engine Sentinel-2 Processor
Thay thế sentinelsat, sử dụng GEE API để tải và xử lý Sentinel-2 data
Tính các vegetation indices: ARI_proxy, NDVI, EVI, SAVI, NDRE
"""

import os
import ee
import geemap
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta
import rasterio
from rasterio.transform import from_bounds

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GEESentinel2Processor:
    """
    Google Earth Engine Sentinel-2 Data Processor
    """
    
    def __init__(self, project_id: str = None, use_cloud_prob: bool = True):
        """
        Khởi tạo GEE processor
        
        Args:
            project_id: Google Cloud Project ID (có bật Earth Engine API)
            use_cloud_prob: Sử dụng COPERNICUS/S2_CLOUD_PROBABILITY để filter mây chính xác hơn
        """
        self.project_id = project_id or os.environ.get("EE_PROJECT_ID", "genial-upgrade-467713-n9")
        self.use_cloud_prob = use_cloud_prob
        self._initialize_ee()
        
    def _initialize_ee(self):
        """
        Khởi tạo Earth Engine với 3-layer fallback authentication
        """
        logger.info("Initializing Google Earth Engine...")
        
        # Layer 1: Thử cached credentials
        try:
            ee.Initialize(project=self.project_id)
            logger.info("✅ EE initialized with cached credentials")
            return
        except Exception as e1:
            logger.info(f"ℹ️ Cached init failed: {e1}")
        
        # Layer 2: Thử geemap convenience method
        try:
            geemap.ee_initialize(project=self.project_id)
            logger.info("✅ EE initialized via geemap.ee_initialize()")
            return
        except Exception as e2:
            logger.info(f"ℹ️ geemap init failed: {e2}")
        
        # Layer 3: CLI fallback (cho Colab)
        try:
            import subprocess
            # Colab authentication
            try:
                from google.colab import auth as gauth
                gauth.authenticate_user()
                logger.info("Authenticated with Google Colab")
            except ImportError:
                pass
            
            subprocess.run(["earthengine", "authenticate", "--quiet"], check=True)
            ee.Initialize(project=self.project_id)
            logger.info("✅ EE initialized via CLI fallback")
        except Exception as e3:
            raise RuntimeError(
                f"❌ Không thể initialize Earth Engine. Errors:\n"
                f"  1. Cached: {e1}\n  2. Geemap: {e2}\n  3. CLI: {e3}\n"
                f"Hãy chạy: earthengine authenticate"
            )
    
    def get_s2_collection(
        self,
        aoi: ee.Geometry,
        start_date: str,
        end_date: str,
        cloud_threshold: float = 40.0
    ) -> ee.ImageCollection:
        """
        Lấy Sentinel-2 ImageCollection với cloud masking
        
        Args:
            aoi: Area of Interest (ee.Geometry)
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            cloud_threshold: Cloud probability threshold (%)
            
        Returns:
            ee.ImageCollection với cloud mask đã apply
        """
        # Sentinel-2 Surface Reflectance (Harmonized)
        s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
              .filterBounds(aoi)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80)))
        
        if self.use_cloud_prob:
            # Join với S2 Cloud Probability
            s2_cloud = (ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                        .filterBounds(aoi)
                        .filterDate(start_date, end_date))
            
            # Join by system:index
            cond = ee.Filter.equals(leftField='system:index', rightField='system:index')
            joined = ee.Join.saveFirst('cloud_mask').apply(s2, s2_cloud, cond)
            
            def add_cloud_bands(img):
                img = ee.Image(img)
                cloud_prob = ee.Image(ee.Algorithms.If(
                    img.get('cloud_mask'),
                    ee.Image(img.get('cloud_mask')).select('probability'),
                    ee.Image.constant(100).toUint8()
                )).rename('cloud_probability')
                return img.addBands(cloud_prob)
            
            s2 = ee.ImageCollection(joined).map(add_cloud_bands)
            
            # Apply cloud mask
            def mask_clouds(img):
                # SCL mask (Scene Classification Layer)
                scl = img.select('SCL')
                # Mask: 0=no_data, 1=saturated, 3=cloud_shadow, 8=cloud_medium, 9=cloud_high, 10=thin_cirrus, 11=snow
                good_scl = scl.remap([0,1,3,8,9,10,11], [0,0,0,0,0,0,0], 1)
                
                # Cloud probability mask
                good_cloud = img.select('cloud_probability').lt(cloud_threshold)
                
                return img.updateMask(good_scl).updateMask(good_cloud)
            
            s2 = s2.map(mask_clouds)
        else:
            # Chỉ dùng SCL
            def mask_scl(img):
                scl = img.select('SCL')
                good = scl.remap([0,1,3,8,9,10,11], [0,0,0,0,0,0,0], 1)
                return img.updateMask(good)
            
            s2 = s2.map(mask_scl)
        
        return s2
    
    @staticmethod
    def add_vegetation_indices(img: ee.Image) -> ee.Image:
        """
        Thêm các vegetation indices vào image
        
        Args:
            img: ee.Image với bands B2, B3, B4, B5, B8
            
        Returns:
            ee.Image với bands mới: ARI_proxy, NDVI, EVI, SAVI, NDRE
        """
        eps = 1e-3
        
        # Scale reflectance từ 0-10000 về 0-1
        b2 = img.select('B2').multiply(1/10000)  # Blue ~490nm
        b3 = img.select('B3').multiply(1/10000)  # Green ~560nm
        b4 = img.select('B4').multiply(1/10000)  # Red ~665nm
        b5 = img.select('B5').multiply(1/10000)  # Red Edge 1 ~705nm
        b8 = img.select('B8').multiply(1/10000)  # NIR ~842nm
        
        # ARI (Anthocyanin Reflectance Index) proxy
        # ARI = (1/Green) - (1/RedEdge)
        ari = b3.add(eps).pow(-1).subtract(b5.add(eps).pow(-1)).rename('ARI_proxy')
        
        # NDVI = (NIR - Red) / (NIR + Red)
        ndvi = b8.subtract(b4).divide(b8.add(b4).add(eps)).rename('NDVI')
        
        # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
        evi = (b8.subtract(b4)
               .multiply(2.5)
               .divide(b8.add(b4.multiply(6)).subtract(b2.multiply(7.5)).add(1.0))
               ).rename('EVI')
        
        # SAVI = 1.5 * (NIR - Red) / (NIR + Red + 0.5)
        savi = (b8.subtract(b4)
                .multiply(1.5)
                .divide(b8.add(b4).add(0.5))
                ).rename('SAVI')
        
        # NDRE = (NIR - RedEdge) / (NIR + RedEdge)
        ndre = b8.subtract(b5).divide(b8.add(b5).add(eps)).rename('NDRE')
        
        return img.addBands([ari, ndvi, evi, savi, ndre])
    
    def export_7channel_geotiff(
        self,
        aoi: ee.Geometry,
        start_date: str,
        end_date: str,
        output_path: str,
        scale: int = 10,
        composite_method: str = 'median'
    ):
        """
        Export 7-channel GeoTIFF: [B3, B4, B5, B8, ARI_proxy, NDVI, EVI]
        
        Args:
            aoi: Area of Interest
            start_date: Start date 'YYYY-MM-DD'
            end_date: End date 'YYYY-MM-DD'
            output_path: Local path to save GeoTIFF
            scale: Resolution in meters (default 10m)
            composite_method: 'median', 'mean', or 'mosaic'
        """
        logger.info(f"Exporting 7-channel GeoTIFF: {start_date} to {end_date}")
        
        # Get collection
        ic = self.get_s2_collection(aoi, start_date, end_date)
        
        # ✅ CHECK: Ensure we have images
        num_images = ic.size().getInfo()
        if num_images == 0:
            raise ValueError(
                f"❌ No Sentinel-2 images found for this AOI and time range!\n"
                f"   AOI: {aoi.bounds().getInfo()}\n"
                f"   Date range: {start_date} to {end_date}\n"
                f"   Try: 1) Expand date range, 2) Check AOI coordinates, 3) Reduce cloud filter"
            )
        logger.info(f"✅ Found {num_images} Sentinel-2 images")
        
        # Add VIs
        ic = ic.map(self.add_vegetation_indices)
        
        # Composite
        if composite_method == 'median':
            composite = ic.median()
        elif composite_method == 'mean':
            composite = ic.mean()
        else:  # mosaic
            composite = ic.mosaic()
        
        # Select 7 channels theo thứ tự Model 1 expect
        # Channels: B3(Green), B4(Red), B5(RedEdge), B8(NIR), ARI_proxy, NDVI, EVI
        image_7ch = composite.select(['B3', 'B4', 'B5', 'B8', 'ARI_proxy', 'NDVI', 'EVI'])
        
        # Export to local
        logger.info(f"Downloading to: {output_path}")
        geemap.ee_export_image(
            image_7ch,
            filename=output_path,
            scale=scale,
            region=aoi,
            file_per_band=False
        )
        logger.info(f"✅ Exported: {output_path}")
    
    def compute_timeseries(
        self,
        aoi: ee.Geometry,
        start_date: str,
        end_date: str,
        scale: int = 20,
        indices: List[str] = ['ARI_proxy', 'NDVI']
    ) -> pd.DataFrame:
        """
        Tính time series của vegetation indices cho AOI
        
        Args:
            aoi: Area of Interest
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            scale: Resolution for reduceRegion (meters)
            indices: List of indices to extract
            
        Returns:
            pd.DataFrame với columns: date, <index1>, <index2>, ...
        """
        logger.info(f"Computing time series for {indices}")
        
        ic = self.get_s2_collection(aoi, start_date, end_date)
        ic = ic.map(self.add_vegetation_indices)
        ic = ic.select(indices)
        
        # Reduce each image to mean
        def reduce_to_mean(img):
            stats = img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=aoi,
                scale=scale,
                maxPixels=1e13,
                bestEffort=True
            )
            date_str = img.date().format('YYYY-MM-dd')
            return ee.Feature(None, stats).set('date', date_str)
        
        fc = ic.map(reduce_to_mean).filter(ee.Filter.notNull(indices))
        
        # Convert to pandas
        df = self._fc_to_dataframe(fc, properties=['date'] + indices)
        
        if len(df):
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    @staticmethod
    def _fc_to_dataframe(fc: ee.FeatureCollection, properties: List[str]) -> pd.DataFrame:
        """
        Convert FeatureCollection to pandas DataFrame (robust, no geemap dependency)
        """
        size = int(fc.size().getInfo())
        if size == 0:
            return pd.DataFrame(columns=properties)
        
        lst = fc.toList(size)
        rows = []
        for i in range(size):
            f = ee.Feature(lst.get(i))
            d = f.toDictionary().getInfo()
            rows.append({k: d.get(k, None) for k in properties})
        
        return pd.DataFrame(rows)
    
    def find_peak_bloom_dates(
        self,
        aoi: ee.Geometry,
        start_date: str,
        end_date: str,
        top_k: int = 3
    ) -> pd.DataFrame:
        """
        Tìm top-K ngày có ARI_proxy cao nhất (ngày nở hoa peak)
        
        Args:
            aoi: Area of Interest
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            top_k: Số ngày top cần lấy
            
        Returns:
            pd.DataFrame với columns: date, ARI_proxy, NDVI, ARI_z_score
        """
        logger.info(f"Finding top-{top_k} peak bloom dates...")
        
        df = self.compute_timeseries(aoi, start_date, end_date, indices=['ARI_proxy', 'NDVI'])
        
        if len(df) == 0:
            logger.warning("Không có dữ liệu time series")
            return pd.DataFrame()
        
        # Z-score normalization
        df['ARI_z'] = (df['ARI_proxy'] - df['ARI_proxy'].mean()) / (df['ARI_proxy'].std() + 1e-9)
        
        # Get top-K
        top = df.nlargest(top_k, 'ARI_z').copy()
        
        logger.info(f"Top-{top_k} dates:")
        for _, row in top.iterrows():
            logger.info(f"  {row['date'].date()}: ARI={row['ARI_proxy']:.4f} (z={row['ARI_z']:.2f})")
        
        return top
    
    def export_hotspot_candidates(
        self,
        aoi: ee.Geometry,
        peak_date: str,
        baseline_start: str,
        baseline_end: str,
        output_csv: str,
        n_samples: int = 150,
        scale: int = 20,
        percentile: int = 95
    ) -> pd.DataFrame:
        """
        Export hotspot candidates dựa trên ARI anomaly
        
        Args:
            aoi: Area of Interest
            peak_date: Ngày peak bloom (YYYY-MM-DD)
            baseline_start: Baseline period start
            baseline_end: Baseline period end
            output_csv: Path to save CSV
            n_samples: Số điểm hotspot cần sample
            scale: Resolution (meters)
            percentile: Percentile threshold cho ARI anomaly
            
        Returns:
            pd.DataFrame với columns: lon, lat, ARI_anom, NDVI, date
        """
        logger.info(f"Extracting hotspot candidates for {peak_date}")
        
        # Peak window: ±10 days
        peak_dt = pd.to_datetime(peak_date)
        peak_start = (peak_dt - timedelta(days=10)).strftime('%Y-%m-%d')
        peak_end = (peak_dt + timedelta(days=11)).strftime('%Y-%m-%d')
        
        # Get peak composite
        ic_peak = self.get_s2_collection(aoi, peak_start, peak_end)
        ic_peak = ic_peak.map(self.add_vegetation_indices)
        im_peak = ic_peak.median().select(['ARI_proxy', 'NDVI'])
        
        # Get baseline composite
        ic_base = self.get_s2_collection(aoi, baseline_start, baseline_end)
        ic_base = ic_base.map(self.add_vegetation_indices)
        im_base = ic_base.median().select(['ARI_proxy', 'NDVI'])
        
        # ARI anomaly
        ari_anom = im_peak.select('ARI_proxy').subtract(im_base.select('ARI_proxy')).rename('ARI_anom')
        
        # Compute percentile threshold
        stats = ari_anom.reduceRegion(
            reducer=ee.Reducer.percentile([percentile]),
            geometry=aoi,
            scale=scale,
            maxPixels=1e13,
            bestEffort=True
        )
        threshold = stats.getInfo().get(f'ARI_anom_p{percentile}', 0)
        logger.info(f"  ARI anomaly p{percentile} threshold: {threshold:.4f}")
        
        # Sample hotspots
        lonlat = ee.Image.pixelLonLat()
        sample_img = (ari_anom
                      .addBands(im_peak.select('NDVI'))
                      .addBands(lonlat.select(['longitude', 'latitude']))
                      .updateMask(ari_anom.gte(threshold)))
        
        samples = (sample_img.sample(
                       region=aoi,
                       scale=scale,
                       numPixels=n_samples * 10,
                       geometries=False,
                       seed=42
                   )
                   .sort('ARI_anom', False)
                   .limit(n_samples))
        
        # Convert to DataFrame
        df = self._fc_to_dataframe(
            samples,
            properties=['longitude', 'latitude', 'ARI_anom', 'NDVI']
        )
        df.rename(columns={'longitude': 'lon', 'latitude': 'lat'}, inplace=True)
        df['date'] = peak_date
        
        # Save CSV
        df.to_csv(output_csv, index=False)
        logger.info(f"✅ Saved {len(df)} hotspot candidates to: {output_csv}")
        
        return df


def create_aoi_from_bounds(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> ee.Geometry:
    """
    Tạo AOI từ bounding box
    
    Args:
        lon_min, lat_min, lon_max, lat_max: Coordinates in EPSG:4326
        
    Returns:
        ee.Geometry.Rectangle
    """
    return ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    # Initialize processor
    processor = GEESentinel2Processor(project_id="genial-upgrade-467713-n9")
    
    # Define AOI (Ha Giang - Tam Giac Mach region)
    aoi = create_aoi_from_bounds(
        lon_min=104.948,
        lat_min=23.05,
        lon_max=105.45,
        lat_max=23.274
    )
    
    # 1. Find peak bloom dates
    top_dates = processor.find_peak_bloom_dates(
        aoi=aoi,
        start_date="2024-10-01",
        end_date="2024-12-15",
        top_k=3
    )
    print("\n=== Top Peak Bloom Dates ===")
    print(top_dates)
    
    # 2. Export hotspot candidates
    if len(top_dates) > 0:
        peak_date = top_dates.iloc[0]['date'].strftime('%Y-%m-%d')
        
        hotspots_df = processor.export_hotspot_candidates(
            aoi=aoi,
            peak_date=peak_date,
            baseline_start="2024-09-01",
            baseline_end="2024-09-30",
            output_csv="data/processed/hotspot_candidates.csv",
            n_samples=150
        )
        print(f"\n=== Hotspot Candidates (n={len(hotspots_df)}) ===")
        print(hotspots_df.head(20))
    
    # 3. Export 7-channel GeoTIFF for Model 1 training
    processor.export_7channel_geotiff(
        aoi=aoi,
        start_date="2024-10-01",
        end_date="2024-11-30",
        output_path="data/raw/sentinel2/ha_giang_7ch_composite.tif",
        scale=10,
        composite_method='median'
    )
