"""
Module thu thập và xử lý dữ liệu Sentinel-2
- Tải ảnh Sentinel-2 Level-2A từ Copernicus
- Lọc mây sử dụng Scene Classification Layer (SCL)
- Tính toán các chỉ số thực vật: NDVI, EVI, SAVI, NDRE
- Xuất dữ liệu đã xử lý
"""

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from datetime import datetime, timedelta
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VegetationIndices:
    """Lớp tính toán các chỉ số thực vật"""
    
    @staticmethod
    def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Vegetation Index
        NDVI = (NIR - Red) / (NIR + Red)
        
        Args:
            red: Kênh Red (Band 4)
            nir: Kênh Near-Infrared (Band 8)
            
        Returns:
            NDVI array, giá trị trong khoảng [-1, 1]
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            ndvi = (nir - red) / (nir + red)
            ndvi = np.where(np.isnan(ndvi), 0, ndvi)
            ndvi = np.clip(ndvi, -1, 1)
        return ndvi
    
    @staticmethod
    def evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray, 
            G: float = 2.5, C1: float = 6.0, C2: float = 7.5, L: float = 1.0) -> np.ndarray:
        """
        Enhanced Vegetation Index
        EVI = G * ((NIR - Red) / (NIR + C1*Red - C2*Blue + L))
        
        Args:
            blue: Kênh Blue (Band 2)
            red: Kênh Red (Band 4)
            nir: Kênh NIR (Band 8)
            G, C1, C2, L: Hệ số của công thức EVI
            
        Returns:
            EVI array
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            numerator = nir - red
            denominator = nir + C1 * red - C2 * blue + L
            evi = G * (numerator / denominator)
            evi = np.where(np.isnan(evi), 0, evi)
            evi = np.clip(evi, -1, 1)
        return evi
    
    @staticmethod
    def savi(red: np.ndarray, nir: np.ndarray, L: float = 0.5) -> np.ndarray:
        """
        Soil-Adjusted Vegetation Index
        SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)
        
        Args:
            red: Kênh Red
            nir: Kênh NIR
            L: Hệ số điều chỉnh đất (0.5 cho thảm thực vật trung bình)
            
        Returns:
            SAVI array
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            savi = ((nir - red) / (nir + red + L)) * (1 + L)
            savi = np.where(np.isnan(savi), 0, savi)
            savi = np.clip(savi, -1, 1)
        return savi
    
    @staticmethod
    def ndre(red_edge: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Red Edge Index
        NDRE = (NIR - RedEdge) / (NIR + RedEdge)
        
        Args:
            red_edge: Kênh Red Edge (Band 5, 6, hoặc 7)
            nir: Kênh NIR
            
        Returns:
            NDRE array
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            ndre = (nir - red_edge) / (nir + red_edge)
            ndre = np.where(np.isnan(ndre), 0, ndre)
            ndre = np.clip(ndre, -1, 1)
        return ndre


class CloudMasking:
    """Lớp xử lý lọc mây sử dụng Scene Classification Layer"""
    
    # Sentinel-2 SCL classification values
    SCL_CLASSES = {
        0: "NO_DATA",
        1: "SATURATED_DEFECTIVE",
        2: "DARK_AREA_PIXELS",
        3: "CLOUD_SHADOWS",
        4: "VEGETATION",
        5: "NOT_VEGETATED",
        6: "WATER",
        7: "UNCLASSIFIED",
        8: "CLOUD_MEDIUM_PROBABILITY",
        9: "CLOUD_HIGH_PROBABILITY",
        10: "THIN_CIRRUS",
        11: "SNOW_ICE"
    }
    
    @staticmethod
    def create_cloud_mask(scl: np.ndarray, 
                          exclude_classes: List[int] = [0, 1, 3, 8, 9, 10, 11]) -> np.ndarray:
        """
        Tạo mặt nạ mây từ Scene Classification Layer
        
        Args:
            scl: Scene Classification Layer array
            exclude_classes: Danh sách các class cần loại bỏ
                             Mặc định: NO_DATA, SATURATED, CLOUD_SHADOWS, CLOUDS, CIRRUS, SNOW
            
        Returns:
            Boolean mask (True = pixel hợp lệ, False = pixel cần loại bỏ)
        """
        mask = np.ones(scl.shape, dtype=bool)
        
        for cls in exclude_classes:
            mask &= (scl != cls)
        
        return mask
    
    @staticmethod
    def apply_mask(data: np.ndarray, mask: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
        """
        Áp dụng mặt nạ lên dữ liệu
        
        Args:
            data: Dữ liệu cần áp dụng mặt nạ
            mask: Boolean mask (True = giữ lại, False = loại bỏ)
            fill_value: Giá trị thay thế cho pixel bị loại bỏ
            
        Returns:
            Masked data array
        """
        masked_data = data.copy().astype(float)
        masked_data[~mask] = fill_value
        return masked_data


class Sentinel2Processor:
    """
    Lớp chính xử lý dữ liệu Sentinel-2
    """
    
    # Sentinel-2 Band configuration (10m, 20m resolution)
    BAND_CONFIG = {
        'B02': {'name': 'Blue', 'resolution': 10, 'wavelength': '490nm'},
        'B03': {'name': 'Green', 'resolution': 10, 'wavelength': '560nm'},
        'B04': {'name': 'Red', 'resolution': 10, 'wavelength': '665nm'},
        'B05': {'name': 'Red Edge 1', 'resolution': 20, 'wavelength': '705nm'},
        'B06': {'name': 'Red Edge 2', 'resolution': 20, 'wavelength': '740nm'},
        'B07': {'name': 'Red Edge 3', 'resolution': 20, 'wavelength': '783nm'},
        'B08': {'name': 'NIR', 'resolution': 10, 'wavelength': '842nm'},
        'B8A': {'name': 'NIR Narrow', 'resolution': 20, 'wavelength': '865nm'},
        'B11': {'name': 'SWIR 1', 'resolution': 20, 'wavelength': '1610nm'},
        'B12': {'name': 'SWIR 2', 'resolution': 20, 'wavelength': '2190nm'},
        'SCL': {'name': 'Scene Classification', 'resolution': 20}
    }
    
    def __init__(self, target_resolution: int = 10, target_crs: str = "EPSG:4326"):
        """
        Khởi tạo Sentinel2Processor
        
        Args:
            target_resolution: Độ phân giải đích (meters)
            target_crs: Hệ tọa độ đích
        """
        self.target_resolution = target_resolution
        self.target_crs = target_crs
        self.vi_calculator = VegetationIndices()
        self.cloud_masker = CloudMasking()
        
        logger.info(f"Khởi tạo Sentinel2Processor: Resolution={target_resolution}m, CRS={target_crs}")
    
    def read_band(self, filepath: str) -> Tuple[np.ndarray, dict]:
        """
        Đọc một band từ file
        
        Args:
            filepath: Đường dẫn đến file band
            
        Returns:
            (data array, metadata dict)
        """
        with rasterio.open(filepath) as src:
            data = src.read(1)
            meta = src.meta.copy()
            transform = src.transform
            crs = src.crs
            
        return data, {'meta': meta, 'transform': transform, 'crs': crs}
    
    def reproject_band(self, 
                       data: np.ndarray, 
                       src_meta: dict, 
                       target_resolution: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        """
        Chiếu lại band về hệ tọa độ và độ phân giải mục tiêu
        
        Args:
            data: Dữ liệu band
            src_meta: Metadata nguồn
            target_resolution: Độ phân giải đích (nếu None, dùng self.target_resolution)
            
        Returns:
            (reprojected data, new metadata)
        """
        if target_resolution is None:
            target_resolution = self.target_resolution
        
        src_crs = src_meta['crs']
        src_transform = src_meta['transform']
        
        # Tính transform và shape mới
        dst_transform, width, height = calculate_default_transform(
            src_crs,
            self.target_crs,
            data.shape[1],
            data.shape[0],
            *rasterio.transform.array_bounds(data.shape[0], data.shape[1], src_transform),
            resolution=target_resolution
        )
        
        # Tạo array mới
        dst_data = np.zeros((height, width), dtype=data.dtype)
        
        # Reproject
        reproject(
            source=data,
            destination=dst_data,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=self.target_crs,
            resampling=Resampling.bilinear
        )
        
        # Update metadata
        new_meta = src_meta['meta'].copy()
        new_meta.update({
            'crs': self.target_crs,
            'transform': dst_transform,
            'width': width,
            'height': height
        })
        
        return dst_data, {'meta': new_meta, 'transform': dst_transform, 'crs': self.target_crs}
    
    def process_scene(self, 
                      scene_dir: str, 
                      output_dir: str,
                      compute_vis: bool = True) -> Dict[str, str]:
        """
        Xử lý một scene Sentinel-2 hoàn chỉnh
        
        Args:
            scene_dir: Thư mục chứa scene Sentinel-2
            output_dir: Thư mục đầu ra
            compute_vis: Có tính các chỉ số thực vật không
            
        Returns:
            Dictionary chứa đường dẫn các file đầu ra
        """
        scene_dir = Path(scene_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Xử lý scene: {scene_dir.name}")
        
        output_files = {}
        
        # Đọc các band cần thiết
        logger.info("Đọc các band...")
        bands = {}
        
        try:
            # Đọc và reproject các band chính
            for band_name in ['B02', 'B03', 'B04', 'B05', 'B08', 'SCL']:
                band_file = list(scene_dir.glob(f"**/*_{band_name}_*.jp2"))
                
                if not band_file:
                    logger.warning(f"Không tìm thấy band {band_name}")
                    continue
                
                data, meta = self.read_band(str(band_file[0]))
                data_reproj, meta_reproj = self.reproject_band(data, meta)
                bands[band_name] = (data_reproj, meta_reproj)
                
                logger.info(f"Đã xử lý band {band_name}: Shape={data_reproj.shape}")
            
            # Tạo cloud mask
            if 'SCL' in bands:
                logger.info("Tạo cloud mask...")
                scl_data = bands['SCL'][0]
                cloud_mask = self.cloud_masker.create_cloud_mask(scl_data)
                
                cloud_percentage = (1 - cloud_mask.sum() / cloud_mask.size) * 100
                logger.info(f"Tỷ lệ mây/pixel không hợp lệ: {cloud_percentage:.2f}%")
            else:
                cloud_mask = np.ones(bands['B04'][0].shape, dtype=bool)
                logger.warning("Không có SCL, bỏ qua cloud masking")
            
            # Tính các chỉ số thực vật
            if compute_vis and all(b in bands for b in ['B02', 'B04', 'B08']):
                logger.info("Tính các chỉ số thực vật...")
                
                blue = bands['B02'][0].astype(float)
                red = bands['B04'][0].astype(float)
                nir = bands['B08'][0].astype(float)
                red_edge = bands.get('B05', (None, None))[0]
                
                # NDVI
                ndvi = self.vi_calculator.ndvi(red, nir)
                ndvi_masked = self.cloud_masker.apply_mask(ndvi, cloud_mask)
                output_path = output_dir / f"{scene_dir.name}_NDVI.tif"
                self._save_raster(ndvi_masked, bands['B04'][1], output_path)
                output_files['ndvi'] = str(output_path)
                logger.info(f"NDVI: min={np.nanmin(ndvi_masked):.3f}, max={np.nanmax(ndvi_masked):.3f}")
                
                # EVI
                evi = self.vi_calculator.evi(blue, red, nir)
                evi_masked = self.cloud_masker.apply_mask(evi, cloud_mask)
                output_path = output_dir / f"{scene_dir.name}_EVI.tif"
                self._save_raster(evi_masked, bands['B04'][1], output_path)
                output_files['evi'] = str(output_path)
                logger.info(f"EVI: min={np.nanmin(evi_masked):.3f}, max={np.nanmax(evi_masked):.3f}")
                
                # SAVI
                savi = self.vi_calculator.savi(red, nir)
                savi_masked = self.cloud_masker.apply_mask(savi, cloud_mask)
                output_path = output_dir / f"{scene_dir.name}_SAVI.tif"
                self._save_raster(savi_masked, bands['B04'][1], output_path)
                output_files['savi'] = str(output_path)
                logger.info(f"SAVI: min={np.nanmin(savi_masked):.3f}, max={np.nanmax(savi_masked):.3f}")
                
                # NDRE (nếu có Red Edge)
                if red_edge is not None:
                    red_edge = red_edge.astype(float)
                    ndre = self.vi_calculator.ndre(red_edge, nir)
                    ndre_masked = self.cloud_masker.apply_mask(ndre, cloud_mask)
                    output_path = output_dir / f"{scene_dir.name}_NDRE.tif"
                    self._save_raster(ndre_masked, bands['B04'][1], output_path)
                    output_files['ndre'] = str(output_path)
                    logger.info(f"NDRE: min={np.nanmin(ndre_masked):.3f}, max={np.nanmax(ndre_masked):.3f}")
            
            logger.info(f"Hoàn thành xử lý scene {scene_dir.name}")
            
        except Exception as e:
            logger.error(f"Lỗi khi xử lý scene {scene_dir.name}: {str(e)}")
            raise
        
        return output_files
    
    def _save_raster(self, data: np.ndarray, metadata: dict, output_path: Path):
        """
        Lưu raster ra file GeoTIFF
        
        Args:
            data: Dữ liệu raster
            metadata: Metadata (transform, crs, etc.)
            output_path: Đường dẫn file đầu ra
        """
        meta = metadata['meta'].copy()
        meta.update({
            'driver': 'GTiff',
            'dtype': 'float32',
            'count': 1,
            'compress': 'lzw'
        })
        
        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(data.astype('float32'), 1)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Xử lý dữ liệu Sentinel-2')
    parser.add_argument('--scene-dir', required=True, help='Thư mục chứa scene Sentinel-2')
    parser.add_argument('--output-dir', required=True, help='Thư mục đầu ra')
    parser.add_argument('--resolution', type=int, default=10, help='Độ phân giải đích (m)')
    
    args = parser.parse_args()
    
    processor = Sentinel2Processor(target_resolution=args.resolution)
    results = processor.process_scene(args.scene_dir, args.output_dir)
    
    print("\n=== Kết quả xử lý ===")
    for vi_name, filepath in results.items():
        print(f"{vi_name.upper()}: {filepath}")
