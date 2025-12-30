"""
Module thu thập và xử lý dữ liệu môi trường
- Tải dữ liệu CO2, nhiệt độ, độ ẩm từ NASA GES DISC / ECMWF
- Tổng hợp theo không gian vào lưới 0.1×0.1 độ
- Tổng hợp theo thời gian (median hàng tuần/tháng)
- Xử lý missing data bằng nearest neighbor interpolation
"""

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from scipy.interpolate import griddata

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EnvironmentalDataProcessor:
    """
    Lớp xử lý dữ liệu môi trường cho Model 2
    """
    
    def __init__(self, grid_geojson_path: str):
        """
        Khởi tạo processor với lưới không gian địa lý
        
        Args:
            grid_geojson_path: Đường dẫn đến file GeoJSON chứa lưới
        """
        self.grid = gpd.read_file(grid_geojson_path)
        logger.info(f"Đã tải lưới với {len(self.grid)} ô")
        
        # Tạo spatial index để tìm kiếm nhanh
        self.grid_sindex = self.grid.sindex
    
    def aggregate_to_grid(
        self, 
        data: xr.DataArray, 
        variable_name: str,
        timestamp: datetime,
        aggregation_method: str = 'median'
    ) -> pd.DataFrame:
        """
        Tổng hợp dữ liệu môi trường vào lưới
        
        Args:
            data: xarray DataArray chứa dữ liệu (lat, lon, value)
            variable_name: Tên biến (co2, temperature, humidity, ndvi)
            timestamp: Timestamp của dữ liệu
            aggregation_method: Phương pháp tổng hợp ('median', 'mean', 'max', 'min')
            
        Returns:
            DataFrame với các cột: grid_cell_id, timestamp, variable_name, value
        """
        logger.info(f"Tổng hợp {variable_name} vào lưới tại {timestamp}")
        
        results = []
        
        # Lặp qua từng ô lưới
        for idx, grid_cell in self.grid.iterrows():
            grid_id = grid_cell['grid_cell_id']
            lat_min = grid_cell['lat_min']
            lat_max = grid_cell['lat_max']
            lon_min = grid_cell['lon_min']
            lon_max = grid_cell['lon_max']
            
            # Trích xuất dữ liệu trong ô lưới
            try:
                subset = data.sel(
                    lat=slice(lat_min, lat_max),
                    lon=slice(lon_min, lon_max)
                )
                
                # Tính toán giá trị tổng hợp
                if aggregation_method == 'median':
                    value = float(subset.median().values)
                elif aggregation_method == 'mean':
                    value = float(subset.mean().values)
                elif aggregation_method == 'max':
                    value = float(subset.max().values)
                elif aggregation_method == 'min':
                    value = float(subset.min().values)
                else:
                    raise ValueError(f"Phương pháp tổng hợp không hỗ trợ: {aggregation_method}")
                
                # Bỏ qua NaN
                if np.isnan(value):
                    value = None
                
                results.append({
                    'grid_cell_id': grid_id,
                    'timestamp': timestamp,
                    'variable': variable_name,
                    'value': value
                })
                
            except Exception as e:
                logger.warning(f"Lỗi khi xử lý ô {grid_id}: {e}")
                results.append({
                    'grid_cell_id': grid_id,
                    'timestamp': timestamp,
                    'variable': variable_name,
                    'value': None
                })
        
        df = pd.DataFrame(results)
        missing_count = df['value'].isna().sum()
        logger.info(f"Hoàn thành. Số ô thiếu dữ liệu: {missing_count}/{len(df)}")
        
        return df
    
    def interpolate_missing_data(
        self, 
        df: pd.DataFrame,
        variable_name: str,
        timestamp: datetime
    ) -> pd.DataFrame:
        """
        Nội suy dữ liệu thiếu bằng nearest neighbor
        
        Args:
            df: DataFrame chứa dữ liệu (có thể có giá trị None)
            variable_name: Tên biến
            timestamp: Timestamp
            
        Returns:
            DataFrame đã được nội suy
        """
        logger.info(f"Nội suy dữ liệu thiếu cho {variable_name} tại {timestamp}")
        
        # Merge với grid để lấy tọa độ
        df_with_coords = df.merge(
            self.grid[['grid_cell_id', 'latitude_center', 'longitude_center']],
            on='grid_cell_id'
        )
        
        # Tách dữ liệu có giá trị và thiếu giá trị
        valid_data = df_with_coords[df_with_coords['value'].notna()].copy()
        missing_data = df_with_coords[df_with_coords['value'].isna()].copy()
        
        if len(missing_data) == 0:
            logger.info("Không có dữ liệu thiếu")
            return df
        
        if len(valid_data) == 0:
            logger.warning("Không có dữ liệu hợp lệ để nội suy")
            return df
        
        logger.info(f"Số ô cần nội suy: {len(missing_data)}")
        
        # Chuẩn bị dữ liệu cho griddata
        points = valid_data[['longitude_center', 'latitude_center']].values
        values = valid_data['value'].values
        xi = missing_data[['longitude_center', 'latitude_center']].values
        
        # Nội suy bằng nearest neighbor
        interpolated_values = griddata(points, values, xi, method='nearest')
        
        # Cập nhật giá trị
        missing_indices = missing_data.index
        df.loc[missing_indices, 'value'] = interpolated_values
        
        logger.info(f"Đã nội suy {len(interpolated_values)} giá trị")
        
        return df
    
    def process_netcdf_timeseries(
        self,
        netcdf_path: str,
        variable_name: str,
        time_aggregation: str = 'weekly',
        spatial_aggregation: str = 'median'
    ) -> pd.DataFrame:
        """
        Xử lý file NetCDF chuỗi thời gian
        
        Args:
            netcdf_path: Đường dẫn file NetCDF
            variable_name: Tên biến trong file NetCDF
            time_aggregation: Tổng hợp thời gian ('daily', 'weekly', 'monthly')
            spatial_aggregation: Tổng hợp không gian ('median', 'mean')
            
        Returns:
            DataFrame chứa chuỗi thời gian cho tất cả ô lưới
        """
        logger.info(f"Xử lý file NetCDF: {netcdf_path}")
        
        # Mở file NetCDF
        ds = xr.open_dataset(netcdf_path)
        
        # Lấy biến cần thiết
        if variable_name not in ds.variables:
            logger.error(f"Biến {variable_name} không tồn tại trong file")
            available_vars = list(ds.variables.keys())
            logger.info(f"Các biến có sẵn: {available_vars}")
            raise ValueError(f"Biến {variable_name} không tìm thấy")
        
        data_var = ds[variable_name]
        
        # Tổng hợp theo thời gian nếu cần
        if time_aggregation == 'weekly':
            data_var = data_var.resample(time='1W').median()
        elif time_aggregation == 'monthly':
            data_var = data_var.resample(time='1M').median()
        elif time_aggregation == 'daily':
            pass  # Giữ nguyên
        else:
            raise ValueError(f"Time aggregation không hỗ trợ: {time_aggregation}")
        
        # Tổng hợp vào lưới cho mỗi timestep
        all_data = []
        
        for time_idx, time_value in enumerate(data_var.time.values):
            timestamp = pd.Timestamp(time_value)
            data_slice = data_var.isel(time=time_idx)
            
            # Tổng hợp không gian vào lưới
            df_timestep = self.aggregate_to_grid(
                data_slice,
                variable_name,
                timestamp,
                aggregation_method=spatial_aggregation
            )
            
            # Nội suy dữ liệu thiếu
            df_timestep = self.interpolate_missing_data(
                df_timestep,
                variable_name,
                timestamp
            )
            
            all_data.append(df_timestep)
        
        # Kết hợp tất cả timesteps
        result_df = pd.concat(all_data, ignore_index=True)
        
        logger.info(f"Hoàn thành xử lý. Tổng số records: {len(result_df)}")
        
        ds.close()
        
        return result_df
    
    def build_unified_dataset(
        self,
        co2_df: pd.DataFrame,
        temp_df: pd.DataFrame,
        humidity_df: pd.DataFrame,
        ndvi_df: pd.DataFrame,
        output_path: str
    ):
        """
        Xây dựng bộ dữ liệu thống nhất từ tất cả các biến
        
        Args:
            co2_df: DataFrame CO2
            temp_df: DataFrame nhiệt độ
            humidity_df: DataFrame độ ẩm
            ndvi_df: DataFrame NDVI
            output_path: Đường dẫn file đầu ra (CSV hoặc Parquet)
            
        Returns:
            Unified DataFrame
        """
        logger.info("Xây dựng bộ dữ liệu thống nhất...")
        
        # Pivot mỗi DataFrame
        co2_pivot = co2_df.pivot(
            index=['grid_cell_id', 'timestamp'],
            columns='variable',
            values='value'
        ).reset_index()
        co2_pivot.columns.name = None
        co2_pivot = co2_pivot.rename(columns={'co2': 'median_co2'})
        
        temp_pivot = temp_df.pivot(
            index=['grid_cell_id', 'timestamp'],
            columns='variable',
            values='value'
        ).reset_index()
        temp_pivot.columns.name = None
        temp_pivot = temp_pivot.rename(columns={'temperature': 'median_temperature'})
        
        humidity_pivot = humidity_df.pivot(
            index=['grid_cell_id', 'timestamp'],
            columns='variable',
            values='value'
        ).reset_index()
        humidity_pivot.columns.name = None
        humidity_pivot = humidity_pivot.rename(columns={'humidity': 'median_humidity'})
        
        ndvi_pivot = ndvi_df.pivot(
            index=['grid_cell_id', 'timestamp'],
            columns='variable',
            values='value'
        ).reset_index()
        ndvi_pivot.columns.name = None
        ndvi_pivot = ndvi_pivot.rename(columns={'ndvi': 'median_ndvi'})
        
        # Merge tất cả
        unified = co2_pivot.merge(temp_pivot, on=['grid_cell_id', 'timestamp'], how='outer')
        unified = unified.merge(humidity_pivot, on=['grid_cell_id', 'timestamp'], how='outer')
        unified = unified.merge(ndvi_pivot, on=['grid_cell_id', 'timestamp'], how='outer')
        
        # Thêm tọa độ
        grid_coords = self.grid[['grid_cell_id', 'latitude_center', 'longitude_center']]
        unified = unified.merge(grid_coords, on='grid_cell_id', how='left')
        
        # Sắp xếp
        unified = unified.sort_values(['grid_cell_id', 'timestamp']).reset_index(drop=True)
        
        # Lưu file
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix == '.parquet':
            unified.to_parquet(output_path, index=False)
        else:
            unified.to_csv(output_path, index=False)
        
        logger.info(f"Đã lưu bộ dữ liệu thống nhất: {output_path}")
        logger.info(f"Shape: {unified.shape}")
        logger.info(f"\nCác cột: {list(unified.columns)}")
        
        return unified


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Xử lý dữ liệu môi trường')
    parser.add_argument('--grid', required=True, help='Đường dẫn file GeoJSON lưới')
    parser.add_argument('--co2-nc', help='File NetCDF CO2')
    parser.add_argument('--temp-nc', help='File NetCDF nhiệt độ')
    parser.add_argument('--humidity-nc', help='File NetCDF độ ẩm')
    parser.add_argument('--output', default='data/processed/unified_dataset.parquet')
    
    args = parser.parse_args()
    
    processor = EnvironmentalDataProcessor(args.grid)
    
    # Xử lý từng biến (ví dụ)
    if args.co2_nc:
        co2_df = processor.process_netcdf_timeseries(
            args.co2_nc, 
            'co2', 
            time_aggregation='monthly'
        )
    
    # Tương tự cho temp, humidity...
    
    logger.info("Hoàn thành!")
