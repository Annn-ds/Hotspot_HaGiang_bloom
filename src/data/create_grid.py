"""
Module tạo lưới không gian địa lý thống nhất
Tạo lưới 0.1×0.1 độ (WGS84 EPSG:4326) cho toàn bộ Region of Interest
"""

import argparse
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon
from pathlib import Path
import logging

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GridGenerator:
    """
    Lớp tạo lưới không gian địa lý thống nhất
    
    Attributes:
        grid_size (float): Kích thước ô lưới (độ), mặc định 0.1
        crs (str): Hệ quy chiếu tọa độ, mặc định EPSG:4326
    """
    
    def __init__(self, grid_size: float = 0.1, crs: str = "EPSG:4326"):
        """
        Khởi tạo GridGenerator
        
        Args:
            grid_size: Kích thước ô lưới tính bằng độ
            crs: Coordinate Reference System
        """
        self.grid_size = grid_size
        self.crs = crs
        logger.info(f"Khởi tạo GridGenerator với kích thước ô: {grid_size}°, CRS: {crs}")
    
    def create_grid(
        self, 
        lat_min: float, 
        lon_min: float, 
        lat_max: float, 
        lon_max: float
    ) -> gpd.GeoDataFrame:
        """
        Tạo lưới không gian địa lý cho khu vực quan tâm
        
        Args:
            lat_min: Vĩ độ tối thiểu
            lon_min: Kinh độ tối thiểu
            lat_max: Vĩ độ tối đa
            lon_max: Kinh độ tối đa
            
        Returns:
            GeoDataFrame chứa lưới với các cột:
                - grid_cell_id: ID duy nhất của ô lưới
                - latitude_center: Vĩ độ tâm ô
                - longitude_center: Kinh độ tâm ô
                - geometry: Polygon của ô lưới
        """
        logger.info(f"Tạo lưới cho khu vực: Lat({lat_min}, {lat_max}), Lon({lon_min}, {lon_max})")
        
        # Tính số lượng ô lưới theo mỗi chiều
        n_lat = int(np.ceil((lat_max - lat_min) / self.grid_size))
        n_lon = int(np.ceil((lon_max - lon_min) / self.grid_size))
        
        total_cells = n_lat * n_lon
        logger.info(f"Tổng số ô lưới sẽ tạo: {total_cells} ({n_lat} x {n_lon})")
        
        # Danh sách để lưu trữ các ô lưới
        grid_cells = []
        
        # Tạo lưới
        for i in range(n_lat):
            for j in range(n_lon):
                # Tính toán ranh giới ô lưới
                lat_lower = lat_min + i * self.grid_size
                lat_upper = lat_lower + self.grid_size
                lon_lower = lon_min + j * self.grid_size
                lon_upper = lon_lower + self.grid_size
                
                # Đảm bảo không vượt quá giới hạn
                lat_upper = min(lat_upper, lat_max)
                lon_upper = min(lon_upper, lon_max)
                
                # Tạo polygon cho ô lưới
                polygon = Polygon([
                    (lon_lower, lat_lower),
                    (lon_upper, lat_lower),
                    (lon_upper, lat_upper),
                    (lon_lower, lat_upper),
                    (lon_lower, lat_lower)
                ])
                
                # Tính tâm ô lưới
                lat_center = (lat_lower + lat_upper) / 2
                lon_center = (lon_lower + lon_upper) / 2
                
                # Tạo ID duy nhất cho ô lưới
                grid_cell_id = f"grid_{lat_center:.2f}_{lon_center:.2f}"
                
                # Thêm vào danh sách
                grid_cells.append({
                    'grid_cell_id': grid_cell_id,
                    'latitude_center': lat_center,
                    'longitude_center': lon_center,
                    'lat_min': lat_lower,
                    'lat_max': lat_upper,
                    'lon_min': lon_lower,
                    'lon_max': lon_upper,
                    'geometry': polygon
                })
        
        # Tạo GeoDataFrame
        gdf = gpd.GeoDataFrame(grid_cells, crs=self.crs)
        
        logger.info(f"Đã tạo thành công {len(gdf)} ô lưới")
        
        return gdf
    
    def save_grid(
        self, 
        gdf: gpd.GeoDataFrame, 
        output_path: str,
        format: str = "geojson"
    ):
        """
        Lưu lưới ra file
        
        Args:
            gdf: GeoDataFrame chứa lưới
            output_path: Đường dẫn file đầu ra
            format: Định dạng file ('geojson', 'shapefile', 'gpkg')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "geojson":
            gdf.to_file(output_path, driver="GeoJSON")
        elif format.lower() == "shapefile":
            gdf.to_file(output_path, driver="ESRI Shapefile")
        elif format.lower() == "gpkg":
            gdf.to_file(output_path, driver="GPKG")
        else:
            raise ValueError(f"Định dạng không hỗ trợ: {format}")
        
        logger.info(f"Đã lưu lưới vào: {output_path}")
    
    def get_grid_cell_by_coords(
        self, 
        gdf: gpd.GeoDataFrame, 
        lat: float, 
        lon: float
    ) -> str:
        """
        Lấy grid_cell_id cho một tọa độ cụ thể
        
        Args:
            gdf: GeoDataFrame chứa lưới
            lat: Vĩ độ
            lon: Kinh độ
            
        Returns:
            grid_cell_id hoặc None nếu không tìm thấy
        """
        from shapely.geometry import Point
        
        point = Point(lon, lat)
        
        # Tìm ô lưới chứa điểm này
        mask = gdf.contains(point)
        
        if mask.any():
            return gdf[mask].iloc[0]['grid_cell_id']
        else:
            # Nếu không tìm thấy chính xác, tìm ô gần nhất
            logger.warning(f"Không tìm thấy ô lưới chứa ({lat}, {lon}), tìm ô gần nhất")
            distances = gdf.geometry.distance(point)
            nearest_idx = distances.idxmin()
            return gdf.loc[nearest_idx, 'grid_cell_id']


def main():
    """Hàm chính để chạy từ command line"""
    parser = argparse.ArgumentParser(
        description='Tạo lưới không gian địa lý thống nhất'
    )
    
    parser.add_argument(
        '--bounds',
        type=str,
        required=True,
        help='Ranh giới ROI dạng: lat_min,lon_min,lat_max,lon_max (VD: 20.0,105.0,23.0,108.0)'
    )
    
    parser.add_argument(
        '--grid-size',
        type=float,
        default=0.1,
        help='Kích thước ô lưới (độ), mặc định 0.1'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/grid/master_grid.geojson',
        help='Đường dẫn file đầu ra'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        default='geojson',
        choices=['geojson', 'shapefile', 'gpkg'],
        help='Định dạng file đầu ra'
    )
    
    args = parser.parse_args()
    
    # Parse bounds
    try:
        lat_min, lon_min, lat_max, lon_max = map(float, args.bounds.split(','))
    except ValueError:
        logger.error("Định dạng bounds không hợp lệ. Sử dụng: lat_min,lon_min,lat_max,lon_max")
        return
    
    # Kiểm tra tính hợp lệ
    if not (-90 <= lat_min < lat_max <= 90):
        logger.error("Vĩ độ không hợp lệ. Phải nằm trong [-90, 90]")
        return
    
    if not (-180 <= lon_min < lon_max <= 180):
        logger.error("Kinh độ không hợp lệ. Phải nằm trong [-180, 180]")
        return
    
    # Tạo lưới
    generator = GridGenerator(grid_size=args.grid_size)
    grid = generator.create_grid(lat_min, lon_min, lat_max, lon_max)
    
    # Lưu file
    generator.save_grid(grid, args.output, format=args.format)
    
    # Thống kê
    logger.info(f"\n=== Thống kê Lưới ===")
    logger.info(f"Tổng số ô: {len(grid)}")
    logger.info(f"Diện tích mỗi ô: ~{args.grid_size * 111}km × {args.grid_size * 111}km")
    logger.info(f"Phạm vi Vĩ độ: [{lat_min}, {lat_max}]")
    logger.info(f"Phạm vi Kinh độ: [{lon_min}, {lon_max}]")


if __name__ == "__main__":
    main()
