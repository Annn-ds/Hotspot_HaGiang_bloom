"""
Pipeline End-to-End
Kết nối Model 1 (Detection) và Model 2 (Validation)
Xử lý từ ảnh vệ tinh đến GeoJSON cuối cùng
"""

import torch
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, Point
from pathlib import Path
import rasterio
from rasterio.windows import Window
import cv2
from typing import List, Dict, Tuple, Optional
import logging
from tqdm import tqdm

# Import models
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.model1_unet import UNetFlowerDetector
from models.model2_validator import EnvironmentalValidator
from data.create_grid import GridGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HotspotDetectionPipeline:
    """
    Pipeline hoàn chỉnh để phát hiện và xác thực điểm nóng hoa nở
    """
    
    def __init__(
        self,
        model1_path: str,
        species_config_path: str,
        grid_geojson_path: str,
        environmental_data_path: str,
        device: str = 'cuda'
    ):
        """
        Khởi tạo pipeline
        
        Args:
            model1_path: Đường dẫn model.pt (Model 1)
            species_config_path: Đường dẫn config loài (Model 2)
            grid_geojson_path: Đường dẫn GeoJSON lưới
            environmental_data_path: Đường dẫn dữ liệu môi trường
            device: 'cuda' hoặc 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Sử dụng device: {self.device}")
        
        # Load Model 1
        logger.info("Loading Model 1 (U-Net)...")
        self.model1 = UNetFlowerDetector(in_channels=7, classes=1)
        self.model1.load_state_dict(torch.load(model1_path, map_location=self.device))
        self.model1.to(self.device)
        self.model1.eval()
        
        # Load Model 2
        logger.info("Loading Model 2 (Validator)...")
        import pandas as pd
        self.validator = EnvironmentalValidator(
            species_config_path=species_config_path,
            use_cv_epsilon=True
        )
        
        # Load environmental data
        if environmental_data_path.endswith('.parquet'):
            self.env_data = pd.read_parquet(environmental_data_path)
        else:
            self.env_data = pd.read_csv(environmental_data_path)
        logger.info(f"Đã load {len(self.env_data)} records dữ liệu môi trường")
        
        # Load grid
        self.grid = gpd.read_file(grid_geojson_path)
        logger.info(f"Đã load lưới với {len(self.grid)} ô")
    
    def tile_image(
        self,
        image_path: str,
        tile_size: int = 256,
        overlap: int = 32
    ) -> List[Dict]:
        """
        Chia ảnh lớn thành các tiles nhỏ
        
        Args:
            image_path: Đường dẫn ảnh lớn
            tile_size: Kích thước tile
            overlap: Pixel overlap giữa các tiles
            
        Returns:
            List of tiles với metadata
        """
        tiles = []
        
        with rasterio.open(image_path) as src:
            width = src.width
            height = src.height
            transform = src.transform
            
            stride = tile_size - overlap
            
            for i in range(0, height - tile_size + 1, stride):
                for j in range(0, width - tile_size + 1, stride):
                    # Đọc tile
                    window = Window(j, i, tile_size, tile_size)
                    tile_data = src.read(window=window)  # (C, H, W)
                    
                    # Tính toán tọa độ địa lý của tile
                    tile_transform = rasterio.windows.transform(window, transform)
                    
                    tiles.append({
                        'data': tile_data,
                        'window': window,
                        'transform': tile_transform,
                        'bounds': rasterio.windows.bounds(window, transform)
                    })
        
        logger.info(f"Đã tạo {len(tiles)} tiles từ ảnh")
        return tiles
    
    def detect_hotspots_in_tile(
        self,
        tile_data: np.ndarray,
        threshold: float = 0.5,
        min_area: int = 100
    ) -> np.ndarray:
        """
        Phát hiện điểm nóng trong một tile bằng Model 1
        
        Args:
            tile_data: Tile data (C, H, W)
            threshold: Probability threshold
            min_area: Diện tích tối thiểu (pixels)
            
        Returns:
            Binary mask (H, W)
        """
        # Chuẩn bị input
        tile_tensor = torch.from_numpy(tile_data).unsqueeze(0).float()  # (1, C, H, W)
        tile_tensor = tile_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model1(tile_tensor)
            probs = torch.sigmoid(logits)
            mask = (probs > threshold).cpu().numpy()[0, 0]  # (H, W)
        
        # Post-processing: loại bỏ vùng nhỏ
        mask = mask.astype(np.uint8) * 255
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Tìm contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Lọc theo diện tích
        filtered_mask = np.zeros_like(mask)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        return (filtered_mask > 0).astype(np.uint8)
    
    def mask_to_polygons(
        self,
        mask: np.ndarray,
        tile_transform: rasterio.Affine,
        crs: str = 'EPSG:4326'
    ) -> List[Polygon]:
        """
        Chuyển đổi binary mask thành polygons với tọa độ địa lý
        
        Args:
            mask: Binary mask (H, W)
            tile_transform: Affine transform của tile
            crs: Coordinate reference system
            
        Returns:
            List of Shapely Polygons
        """
        polygons = []
        
        # Tìm contours
        contours, _ = cv2.findContours(
            (mask * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            if len(contour) < 3:
                continue
            
            # Chuyển đổi pixel coords sang geo coords
            geo_coords = []
            for point in contour:
                px, py = point[0]
                # Rasterio transform: (col, row) -> (x, y)
                x, y = tile_transform * (px, py)
                geo_coords.append((x, y))
            
            # Tạo polygon
            if len(geo_coords) >= 3:
                polygon = Polygon(geo_coords)
                if polygon.is_valid and polygon.area > 0:
                    polygons.append(polygon)
        
        return polygons
    
    def get_grid_cell_for_polygon(self, polygon: Polygon) -> Optional[str]:
        """
        Lấy grid_cell_id cho một polygon
        
        Args:
            polygon: Shapely Polygon
            
        Returns:
            grid_cell_id hoặc None
        """
        # Tính centroid
        centroid = polygon.centroid
        
        # Tìm ô lưới chứa centroid
        for idx, row in self.grid.iterrows():
            if row.geometry.contains(centroid):
                return row['grid_cell_id']
        
        # Nếu không tìm thấy, tìm ô gần nhất
        distances = self.grid.geometry.distance(centroid)
        nearest_idx = distances.idxmin()
        return self.grid.loc[nearest_idx, 'grid_cell_id']
    
    def process_roi(
        self,
        image_path: str,
        output_geojson: str,
        tile_size: int = 256,
        overlap: int = 32,
        detection_threshold: float = 0.5,
        min_hotspot_area: int = 100
    ) -> gpd.GeoDataFrame:
        """
        Xử lý toàn bộ ROI
        
        Args:
            image_path: Đường dẫn ảnh vệ tinh lớn
            output_geojson: Đường dẫn file GeoJSON đầu ra
            tile_size: Kích thước tile
            overlap: Overlap giữa tiles
            detection_threshold: Threshold cho Model 1
            min_hotspot_area: Diện tích tối thiểu (pixels)
            
        Returns:
            GeoDataFrame chứa điểm nóng đã xác thực
        """
        logger.info("=" * 60)
        logger.info("BẮT ĐẦU XỬ LÝ PIPELINE END-TO-END")
        logger.info("=" * 60)
        
        # Bước 1: Chia nhỏ ảnh
        logger.info("\n[Bước 1/4] Chia nhỏ ảnh thành tiles...")
        tiles = self.tile_image(image_path, tile_size, overlap)
        
        # Bước 2: Phát hiện điểm nóng (Model 1)
        logger.info("\n[Bước 2/4] Phát hiện điểm nóng bằng Model 1...")
        all_polygons = []
        
        for tile in tqdm(tiles, desc="Processing tiles"):
            # Detect
            mask = self.detect_hotspots_in_tile(
                tile['data'],
                threshold=detection_threshold,
                min_area=min_hotspot_area
            )
            
            # Convert to polygons
            if mask.sum() > 0:
                polygons = self.mask_to_polygons(mask, tile['transform'])
                all_polygons.extend(polygons)
        
        logger.info(f"Tìm thấy {len(all_polygons)} điểm nóng tiềm năng")
        
        if len(all_polygons) == 0:
            logger.warning("Không tìm thấy điểm nóng nào!")
            return gpd.GeoDataFrame()
        
        # Bước 3: Xác thực với Model 2
        logger.info("\n[Bước 3/4] Xác thực điểm nóng bằng Model 2...")
        validated_hotspots = []
        
        for idx, polygon in enumerate(tqdm(all_polygons, desc="Validating")):
            # Lấy grid cell
            grid_id = self.get_grid_cell_for_polygon(polygon)
            
            if grid_id is None:
                continue
            
            # Xác thực
            validation_result = self.validator.validate_grid_cell(grid_id, self.env_data)
            
            if validation_result['decision'] == 'ACCEPT':
                hotspot = {
                    'hotspot_id': f"HS_{idx:04d}",
                    'species_name': validation_result['species_name'],
                    'grid_cell_id': grid_id,
                    'kq_score': validation_result['KQ'],
                    'instability_score_M': validation_result['M'],
                    'alpha_co2': validation_result['alpha_dict']['co2'],
                    'alpha_temperature': validation_result['alpha_dict']['temperature'],
                    'alpha_humidity': validation_result['alpha_dict']['humidity'],
                    'alpha_ndvi': validation_result['alpha_dict']['ndvi'],
                    'geometry': polygon
                }
                validated_hotspots.append(hotspot)
        
        logger.info(f"Số điểm nóng được chấp nhận: {len(validated_hotspots)}")
        
        # Bước 4: Xuất GeoJSON
        logger.info("\n[Bước 4/4] Xuất kết quả ra GeoJSON...")
        
        if len(validated_hotspots) == 0:
            logger.warning("Không có điểm nóng nào được xác thực!")
            return gpd.GeoDataFrame()
        
        gdf = gpd.GeoDataFrame(validated_hotspots, crs='EPSG:4326')
        
        # Lưu file
        output_path = Path(output_geojson)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(output_path, driver='GeoJSON')
        
        logger.info(f"\n✓ Đã lưu kết quả: {output_path}")
        logger.info(f"✓ Tổng số điểm nóng đã xác thực: {len(gdf)}")
        
        return gdf


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Pipeline End-to-End')
    parser.add_argument('--model1', required=True, help='Đường dẫn model.pt')
    parser.add_argument('--species-config', required=True, help='Config loài (YAML)')
    parser.add_argument('--grid', required=True, help='File GeoJSON lưới')
    parser.add_argument('--env-data', required=True, help='Dữ liệu môi trường')
    parser.add_argument('--image', required=True, help='Ảnh vệ tinh ROI')
    parser.add_argument('--output', required=True, help='File GeoJSON đầu ra')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    
    args = parser.parse_args()
    
    # Chạy pipeline
    pipeline = HotspotDetectionPipeline(
        model1_path=args.model1,
        species_config_path=args.species_config,
        grid_geojson_path=args.grid,
        environmental_data_path=args.env_data,
        device=args.device
    )
    
    result = pipeline.process_roi(
        image_path=args.image,
        output_geojson=args.output
    )
