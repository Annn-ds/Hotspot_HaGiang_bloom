"""
NASA GES DISC Environmental Data Downloader
Download CO2, Temperature, Humidity/Soil Moisture từ NASA Earthdata
Datasets:
  - OCO2_L2_CO2Prior_11.2: CO2 concentration
  - TRPSDL2TATMAIRSFS_1: Temperature (TROPESS AIRS-Aqua)
  - LPRM_AMSR2_DS_A_SOILM3_001: Soil Moisture
"""

import os
import requests
import netCDF4 as nc
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import logging
from tqdm import tqdm
import geopandas as gpd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GESDISCDownloader:
    """
    NASA GES DISC Data Downloader với authentication
    """
    
    # Dataset configurations
    DATASETS = {
        'co2': {
            'name': 'OCO2_L2_CO2Prior',
            'version': '11.2',
            'short_name': 'OCO2_L2_CO2Prior_11.2',
            'url_pattern': 'https://disc.gsfc.nasa.gov/api/data/download',
            'variable': 'xco2_prior',  # Column CO2
            'description': 'OCO-2 Level 2 CO2 Prior'
        },
        'temperature': {
            'name': 'TRPSDL2TATMAIRSFS',
            'version': '1',
            'short_name': 'TRPSDL2TATMAIRSFS_1',
            'url_pattern': 'https://disc.gsfc.nasa.gov/api/data/download',
            'variable': 'temperature',
            'description': 'TROPESS AIRS-Aqua L2 Temperature'
        },
        'soil_moisture': {
            'name': 'LPRM_AMSR2_DS_A_SOILM3',
            'version': '001',
            'short_name': 'LPRM_AMSR2_DS_A_SOILM3_001',
            'url_pattern': 'https://disc.gsfc.nasa.gov/api/data/download',
            'variable': 'soil_moisture',
            'description': 'AMSR2 Soil Moisture Level 3'
        }
    }
    
    def __init__(self, username: str = None, password: str = None):
        """
        Khởi tạo downloader
        
        Args:
            username: NASA Earthdata username (hoặc set env var EARTHDATA_USERNAME)
            password: NASA Earthdata password (hoặc set env var EARTHDATA_PASSWORD)
        """
        self.username = username or os.environ.get('EARTHDATA_USERNAME')
        self.password = password or os.environ.get('EARTHDATA_PASSWORD')
        
        if not self.username or not self.password:
            raise ValueError(
                "❌ Cần cung cấp NASA Earthdata credentials!\n"
                "Đăng ký tại: https://urs.earthdata.nasa.gov/users/new\n"
                "Sau đó set env vars: EARTHDATA_USERNAME, EARTHDATA_PASSWORD"
            )
        
        self.session = self._create_session()
        logger.info(f"✅ Authenticated as: {self.username}")
    
    def _create_session(self) -> requests.Session:
        """
        Tạo authenticated session cho NASA Earthdata
        """
        session = requests.Session()
        session.auth = (self.username, self.password)
        
        # Test authentication
        test_url = "https://urs.earthdata.nasa.gov/api/users/find_or_create_token"
        try:
            response = session.post(test_url)
            response.raise_for_status()
            logger.info("NASA Earthdata authentication successful")
        except Exception as e:
            raise ValueError(f"Authentication failed: {e}")
        
        return session
    
    def search_granules(
        self,
        dataset_key: str,
        start_date: str,
        end_date: str,
        bbox: Tuple[float, float, float, float] = None
    ) -> List[str]:
        """
        Tìm kiếm granules (files) có sẵn
        
        Args:
            dataset_key: 'co2', 'temperature', 'soil_moisture'
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            bbox: (lon_min, lat_min, lon_max, lat_max) hoặc None (toàn cầu)
            
        Returns:
            List of download URLs
        """
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}. Choose from {list(self.DATASETS.keys())}")
        
        dataset = self.DATASETS[dataset_key]
        logger.info(f"Searching {dataset['description']} from {start_date} to {end_date}")
        
        # CMR (Common Metadata Repository) search
        cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
        params = {
            'short_name': dataset['short_name'],
            'temporal': f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
            'page_size': 2000
        }
        
        if bbox:
            lon_min, lat_min, lon_max, lat_max = bbox
            params['bounding_box'] = f"{lon_min},{lat_min},{lon_max},{lat_max}"
        
        response = self.session.get(cmr_url, params=params)
        response.raise_for_status()
        granules = response.json()['feed']['entry']
        
        logger.info(f"Found {len(granules)} granules")
        
        # Extract download URLs
        urls = []
        for granule in granules:
            for link in granule.get('links', []):
                if link.get('rel') == 'http://esipfed.org/ns/fedsearch/1.1/data#':
                    urls.append(link['href'])
        
        return urls
    
    def download_file(self, url: str, output_path: str, overwrite: bool = False):
        """
        Download single file với progress bar
        
        Args:
            url: Download URL
            output_path: Local path to save
            overwrite: Overwrite nếu file đã tồn tại
        """
        output_path = Path(output_path)
        
        if output_path.exists() and not overwrite:
            logger.info(f"⏭️  File exists, skipping: {output_path.name}")
            return
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading: {url}")
        response = self.session.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(output_path, 'wb') as f, tqdm(
            desc=output_path.name,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        logger.info(f"✅ Downloaded: {output_path}")
    
    def batch_download(
        self,
        dataset_key: str,
        start_date: str,
        end_date: str,
        output_dir: str,
        bbox: Tuple[float, float, float, float] = None,
        max_files: int = None
    ) -> List[str]:
        """
        Batch download multiple files
        
        Args:
            dataset_key: 'co2', 'temperature', 'soil_moisture'
            start_date: 'YYYY-MM-DD'
            end_date: 'YYYY-MM-DD'
            output_dir: Directory to save files
            bbox: (lon_min, lat_min, lon_max, lat_max)
            max_files: Giới hạn số file download (for testing)
            
        Returns:
            List of downloaded file paths
        """
        urls = self.search_granules(dataset_key, start_date, end_date, bbox)
        
        if max_files:
            urls = urls[:max_files]
            logger.info(f"Limiting to {max_files} files for testing")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        downloaded = []
        for i, url in enumerate(urls, 1):
            filename = Path(url).name
            output_path = output_dir / filename
            
            try:
                self.download_file(url, str(output_path))
                downloaded.append(str(output_path))
            except Exception as e:
                logger.error(f"Failed to download {url}: {e}")
        
        logger.info(f"✅ Downloaded {len(downloaded)}/{len(urls)} files to: {output_dir}")
        return downloaded


class EnvironmentalDataProcessor:
    """
    Xử lý NetCDF environmental data và aggregate theo grid
    """
    
    def __init__(self, grid_geojson_path: str):
        """
        Args:
            grid_geojson_path: Path to grid GeoJSON
        """
        self.grid = gpd.read_file(grid_geojson_path)
        logger.info(f"Loaded grid with {len(self.grid)} cells")
    
    def load_netcdf_files(self, file_paths: List[str], variable: str) -> xr.DataArray:
        """
        Load multiple NetCDF files và concat theo time
        
        Args:
            file_paths: List of NetCDF file paths
            variable: Variable name to extract
            
        Returns:
            xr.DataArray với dimensions (time, lat, lon)
        """
        logger.info(f"Loading {len(file_paths)} NetCDF files...")
        
        datasets = []
        for fp in tqdm(file_paths, desc="Loading NetCDF"):
            try:
                ds = xr.open_dataset(fp)
                if variable in ds:
                    datasets.append(ds[variable])
                else:
                    logger.warning(f"Variable '{variable}' not found in {Path(fp).name}")
            except Exception as e:
                logger.error(f"Failed to load {fp}: {e}")
        
        if not datasets:
            raise ValueError(f"No valid data found for variable '{variable}'")
        
        # Concatenate along time dimension
        data = xr.concat(datasets, dim='time')
        logger.info(f"Loaded data shape: {data.shape}")
        
        return data
    
    def aggregate_to_grid(
        self,
        data: xr.DataArray,
        output_parquet: str,
        aggregation: str = 'median'
    ) -> pd.DataFrame:
        """
        Aggregate environmental data theo grid cells
        
        Args:
            data: xr.DataArray với dims (time, lat, lon)
            output_parquet: Output file path
            aggregation: 'median', 'mean', 'std'
            
        Returns:
            pd.DataFrame với columns: grid_cell_id, timestamp, value
        """
        logger.info(f"Aggregating to {len(self.grid)} grid cells ({aggregation})...")
        
        rows = []
        
        for idx, cell in tqdm(self.grid.iterrows(), total=len(self.grid), desc="Grid aggregation"):
            bounds = cell.geometry.bounds  # (minx, miny, maxx, maxy)
            lon_min, lat_min, lon_max, lat_max = bounds
            
            # Select data within grid cell
            subset = data.sel(
                lon=slice(lon_min, lon_max),
                lat=slice(lat_min, lat_max)
            )
            
            # Aggregate over space
            if aggregation == 'median':
                timeseries = subset.median(dim=['lat', 'lon'])
            elif aggregation == 'mean':
                timeseries = subset.mean(dim=['lat', 'lon'])
            elif aggregation == 'std':
                timeseries = subset.std(dim=['lat', 'lon'])
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")
            
            # Convert to records
            for t, val in zip(timeseries.time.values, timeseries.values):
                if not np.isnan(val):
                    rows.append({
                        'grid_cell_id': cell['grid_cell_id'],
                        'timestamp': pd.Timestamp(t),
                        'value': float(val)
                    })
        
        df = pd.DataFrame(rows)
        
        # Save
        df.to_parquet(output_parquet, index=False)
        logger.info(f"✅ Saved aggregated data: {output_parquet} ({len(df)} records)")
        
        return df
    
    @staticmethod
    def compute_alpha_epsilon(timeseries: pd.Series, method: str = 'cv') -> Tuple[float, float]:
        """
        Tính alpha (median) và epsilon (stability metric) cho Model 2
        
        Args:
            timeseries: pd.Series of values
            method: 'cv' (coefficient of variation) or 'original'
            
        Returns:
            (alpha, epsilon)
        """
        if len(timeseries) == 0:
            return np.nan, np.nan
        
        alpha = float(timeseries.median())
        
        if method == 'cv':
            # Coefficient of Variation
            epsilon = float(timeseries.std() / (timeseries.mean() + 1e-9))
        else:
            # Original formula: β = 2*max + min, ε = α * |β - α|
            beta = 2 * timeseries.max() + timeseries.min()
            epsilon = alpha * abs(beta - alpha)
        
        return alpha, epsilon
    
    def prepare_model2_input(
        self,
        co2_files: List[str],
        temp_files: List[str],
        humidity_files: List[str],
        output_parquet: str
    ) -> pd.DataFrame:
        """
        Tổng hợp tất cả environmental variables cho Model 2
        
        Args:
            co2_files: List of CO2 NetCDF files
            temp_files: List of temperature NetCDF files
            humidity_files: List of humidity/soil moisture NetCDF files
            output_parquet: Unified output file
            
        Returns:
            pd.DataFrame với columns: grid_cell_id, co2_alpha, co2_epsilon, temp_alpha, temp_epsilon, ...
        """
        logger.info("Preparing unified dataset for Model 2...")
        
        # Load and aggregate each variable
        co2_data = self.load_netcdf_files(co2_files, 'xco2_prior')
        temp_data = self.load_netcdf_files(temp_files, 'temperature')
        humidity_data = self.load_netcdf_files(humidity_files, 'soil_moisture')
        
        # Aggregate to grid
        co2_df = self.aggregate_to_grid(co2_data, 'temp_co2.parquet')
        temp_df = self.aggregate_to_grid(temp_data, 'temp_temp.parquet')
        humidity_df = self.aggregate_to_grid(humidity_data, 'temp_humidity.parquet')
        
        # Compute alpha/epsilon per grid cell
        results = []
        
        for grid_id in tqdm(self.grid['grid_cell_id'], desc="Computing alpha/epsilon"):
            co2_ts = co2_df[co2_df['grid_cell_id'] == grid_id]['value']
            temp_ts = temp_df[temp_df['grid_cell_id'] == grid_id]['value']
            hum_ts = humidity_df[humidity_df['grid_cell_id'] == grid_id]['value']
            
            co2_alpha, co2_eps = self.compute_alpha_epsilon(co2_ts)
            temp_alpha, temp_eps = self.compute_alpha_epsilon(temp_ts)
            hum_alpha, hum_eps = self.compute_alpha_epsilon(hum_ts)
            
            results.append({
                'grid_cell_id': grid_id,
                'co2_alpha': co2_alpha,
                'co2_epsilon': co2_eps,
                'temperature_alpha': temp_alpha,
                'temperature_epsilon': temp_eps,
                'humidity_alpha': hum_alpha,
                'humidity_epsilon': hum_eps
            })
        
        df = pd.DataFrame(results)
        df.to_parquet(output_parquet, index=False)
        logger.info(f"✅ Unified dataset saved: {output_parquet}")
        
        return df


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    # Setup credentials
    USERNAME = os.environ.get('EARTHDATA_USERNAME', 'your_username')
    PASSWORD = os.environ.get('EARTHDATA_PASSWORD', 'your_password')
    
    # Initialize downloader
    downloader = GESDISCDownloader(username=USERNAME, password=PASSWORD)
    
    # Define AOI (Ha Giang region)
    bbox = (104.5, 22.0, 106.0, 23.5)  # (lon_min, lat_min, lon_max, lat_max)
    
    # Download CO2 data
    co2_files = downloader.batch_download(
        dataset_key='co2',
        start_date='2024-01-01',
        end_date='2024-12-31',
        output_dir='data/raw/environmental/co2',
        bbox=bbox,
        max_files=5  # Limit for testing
    )
    
    # Download Temperature data
    temp_files = downloader.batch_download(
        dataset_key='temperature',
        start_date='2024-01-01',
        end_date='2024-12-31',
        output_dir='data/raw/environmental/temperature',
        bbox=bbox,
        max_files=5
    )
    
    # Download Soil Moisture data
    humidity_files = downloader.batch_download(
        dataset_key='soil_moisture',
        start_date='2024-01-01',
        end_date='2024-12-31',
        output_dir='data/raw/environmental/humidity',
        bbox=bbox,
        max_files=5
    )
    
    # Process and aggregate to grid
    processor = EnvironmentalDataProcessor(grid_geojson_path='data/grid/master_grid.geojson')
    
    unified_df = processor.prepare_model2_input(
        co2_files=co2_files,
        temp_files=temp_files,
        humidity_files=humidity_files,
        output_parquet='data/processed/unified_dataset.parquet'
    )
    
    print("\n=== Unified Dataset ===")
    print(unified_df.head())
    print(f"\nTotal grid cells: {len(unified_df)}")
