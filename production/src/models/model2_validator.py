"""
Model 2: Engine Xác thực Môi trường
Triển khai thuật toán xác thực điểm nóng dựa trên điều kiện môi trường
Tính toán α (alpha), β (beta), ε (epsilon), M (instability score), và KQ (final score)
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EnvironmentalValidator:
    """
    Engine xác thực điểm nóng dựa trên điều kiện môi trường
    """
    
    VARIABLES = ['co2', 'temperature', 'humidity', 'ndvi']
    
    def __init__(
        self, 
        species_config_path: str,
        use_cv_epsilon: bool = True
    ):
        """
        Khởi tạo validator
        
        Args:
            species_config_path: Đường dẫn file YAML cấu hình loài
            use_cv_epsilon: Dùng Coefficient of Variation cho epsilon (True) 
                           hoặc công thức gốc (False)
        """
        self.species_config = self._load_species_config(species_config_path)
        self.use_cv_epsilon = use_cv_epsilon
        
        logger.info(f"Khởi tạo validator cho loài: {self.species_config['species_name']}")
        logger.info(f"Phương pháp tính epsilon: {'CV' if use_cv_epsilon else 'Original'}")
    
    def _load_species_config(self, config_path: str) -> Dict:
        """
        Tải cấu hình loài từ file YAML
        
        Args:
            config_path: Đường dẫn file YAML
            
        Returns:
            Dictionary chứa cấu hình
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Validate config
        required_keys = ['species_name', 'weights', 'threshold']
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Config thiếu key: {key}")
        
        # Validate weights
        weights = config['weights']
        if not all(var in weights for var in self.VARIABLES):
            raise ValueError(f"Weights phải chứa tất cả: {self.VARIABLES}")
        
        # Normalize weights to sum to 1.0
        total_weight = sum(weights.values())
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(f"Tổng weights = {total_weight}, đang chuẩn hóa về 1.0")
            for var in self.VARIABLES:
                weights[var] = weights[var] / total_weight
        
        return config
    
    def compute_alpha(self, timeseries: pd.Series) -> float:
        """
        Tính tham số α (alpha) - giá trị trung vị của chuỗi thời gian
        
        Args:
            timeseries: Pandas Series chứa chuỗi thời gian
            
        Returns:
            Giá trị α (median)
        """
        return float(timeseries.median())
    
    def compute_beta_epsilon_original(
        self, 
        timeseries: pd.Series
    ) -> Tuple[float, float]:
        """
        Tính β và ε theo công thức gốc
        
        β_i = 2 * max(thuộc tính_i) + min(thuộc tính_i)
        ε_i = α_i * |β_i - α_i|
        
        Args:
            timeseries: Pandas Series chứa chuỗi thời gian
            
        Returns:
            (beta, epsilon)
        """
        max_val = float(timeseries.max())
        min_val = float(timeseries.min())
        
        beta = 2 * max_val + min_val
        
        alpha = self.compute_alpha(timeseries)
        epsilon = alpha * abs(beta - alpha)
        
        return beta, epsilon
    
    def compute_epsilon_cv(self, timeseries: pd.Series) -> float:
        """
        Tính ε bằng Coefficient of Variation (CV)
        
        CV = std(timeseries) / mean(timeseries)
        
        Đây là phương pháp đề xuất thay thế, mạnh mẽ hơn về mặt thống kê
        
        Args:
            timeseries: Pandas Series chứa chuỗi thời gian
            
        Returns:
            epsilon (CV)
        """
        std_val = float(timeseries.std())
        mean_val = float(timeseries.mean())
        
        if abs(mean_val) < 1e-10:
            logger.warning("Mean gần 0, trả về CV = 0")
            return 0.0
        
        cv = std_val / abs(mean_val)
        
        return cv
    
    def compute_instability_score(
        self,
        timeseries_dict: Dict[str, pd.Series]
    ) -> Tuple[Dict[str, float], float]:
        """
        Tính điểm bất ổn M = Σ ε_i
        
        Args:
            timeseries_dict: Dictionary {variable_name: timeseries}
                            VD: {'co2': Series, 'temperature': Series, ...}
            
        Returns:
            (epsilon_dict, M_score)
        """
        epsilon_dict = {}
        
        for var in self.VARIABLES:
            if var not in timeseries_dict:
                raise ValueError(f"Thiếu chuỗi thời gian cho biến: {var}")
            
            ts = timeseries_dict[var]
            
            if self.use_cv_epsilon:
                epsilon = self.compute_epsilon_cv(ts)
            else:
                _, epsilon = self.compute_beta_epsilon_original(ts)
            
            epsilon_dict[var] = epsilon
        
        # Tổng sai số M
        M = sum(epsilon_dict.values())
        
        return epsilon_dict, M
    
    def compute_final_score(
        self,
        timeseries_dict: Dict[str, pd.Series]
    ) -> Dict:
        """
        Tính điểm KQ cuối cùng
        
        KQ = Σ (final_weight_i * α_i)
        
        Trong đó:
        - total_weight = 1 - M
        - normalized_weight_i = x_i / Σ(x_i)
        - final_weight_i = normalized_weight_i * total_weight
        
        Args:
            timeseries_dict: Dictionary chứa chuỗi thời gian
            
        Returns:
            Dictionary chứa:
                - alpha_dict: {variable: alpha_value}
                - epsilon_dict: {variable: epsilon_value}
                - M: instability score
                - KQ: final score
                - decision: 'ACCEPT' hoặc 'REJECT'
                - details: thông tin chi tiết
        """
        # Bước 1: Tính α cho mỗi biến
        alpha_dict = {}
        for var in self.VARIABLES:
            alpha_dict[var] = self.compute_alpha(timeseries_dict[var])
        
        # Bước 2: Tính ε và M
        epsilon_dict, M = self.compute_instability_score(timeseries_dict)
        
        # Bước 3: Tính total_weight = 1 - M
        total_weight = 1.0 - M
        
        # Nếu M >= 1, total_weight sẽ <= 0, tự động reject
        if total_weight <= 0:
            logger.warning(f"M score quá cao ({M:.4f}), tự động REJECT")
            return {
                'alpha_dict': alpha_dict,
                'epsilon_dict': epsilon_dict,
                'M': M,
                'total_weight': total_weight,
                'KQ': 0.0,
                'decision': 'REJECT',
                'reason': 'M_score_too_high'
            }
        
        # Bước 4: Chuẩn hóa trọng số ban đầu
        weights = self.species_config['weights']
        weight_sum = sum(weights.values())
        normalized_weights = {var: weights[var] / weight_sum for var in self.VARIABLES}
        
        # Bước 5: Tính final weights
        final_weights = {
            var: normalized_weights[var] * total_weight 
            for var in self.VARIABLES
        }
        
        # Bước 6: Tính KQ score
        KQ = sum(final_weights[var] * alpha_dict[var] for var in self.VARIABLES)
        
        # Bước 7: Ra quyết định
        threshold = self.species_config['threshold']
        kq_min = threshold['kq_min']
        kq_max = threshold['kq_max']
        
        if kq_min <= KQ <= kq_max:
            decision = 'ACCEPT'
            reason = 'within_threshold'
        else:
            decision = 'REJECT'
            if KQ < kq_min:
                reason = 'below_min_threshold'
            else:
                reason = 'above_max_threshold'
        
        # Kết quả chi tiết
        result = {
            'species_name': self.species_config['species_name'],
            'alpha_dict': alpha_dict,
            'epsilon_dict': epsilon_dict,
            'M': M,
            'total_weight': total_weight,
            'normalized_weights': normalized_weights,
            'final_weights': final_weights,
            'KQ': KQ,
            'threshold_min': kq_min,
            'threshold_max': kq_max,
            'decision': decision,
            'reason': reason
        }
        
        return result
    
    def validate_grid_cell(
        self,
        grid_cell_id: str,
        environmental_data: pd.DataFrame
    ) -> Dict:
        """
        Xác thực một ô lưới cụ thể
        
        Args:
            grid_cell_id: ID của ô lưới
            environmental_data: DataFrame chứa dữ liệu môi trường
                               Cần có cột: grid_cell_id, timestamp, 
                               median_co2, median_temperature, 
                               median_humidity, median_ndvi
            
        Returns:
            Dictionary chứa kết quả xác thực
        """
        # Lọc dữ liệu cho ô lưới này
        cell_data = environmental_data[
            environmental_data['grid_cell_id'] == grid_cell_id
        ].copy()
        
        if len(cell_data) == 0:
            logger.error(f"Không tìm thấy dữ liệu cho ô lưới: {grid_cell_id}")
            return {
                'grid_cell_id': grid_cell_id,
                'decision': 'REJECT',
                'reason': 'no_data',
                'KQ': 0.0
            }
        
        # Sắp xếp theo timestamp
        cell_data = cell_data.sort_values('timestamp')
        
        # Tạo dictionary chuỗi thời gian
        timeseries_dict = {
            'co2': cell_data['median_co2'],
            'temperature': cell_data['median_temperature'],
            'humidity': cell_data['median_humidity'],
            'ndvi': cell_data['median_ndvi']
        }
        
        # Kiểm tra missing values
        for var, ts in timeseries_dict.items():
            if ts.isna().any():
                logger.warning(f"Biến {var} có giá trị thiếu trong ô {grid_cell_id}")
                # Fill NaN bằng median
                timeseries_dict[var] = ts.fillna(ts.median())
        
        # Tính điểm
        result = self.compute_final_score(timeseries_dict)
        result['grid_cell_id'] = grid_cell_id
        
        return result
    
    def batch_validate(
        self,
        grid_cell_ids: List[str],
        environmental_data: pd.DataFrame,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Xác thực nhiều ô lưới cùng lúc
        
        Args:
            grid_cell_ids: Danh sách IDs cần xác thực
            environmental_data: DataFrame chứa dữ liệu môi trường
            show_progress: Hiển thị progress bar
            
        Returns:
            DataFrame chứa kết quả xác thực cho tất cả ô
        """
        results = []
        
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(grid_cell_ids, desc="Validating grid cells")
        else:
            iterator = grid_cell_ids
        
        for grid_id in iterator:
            result = self.validate_grid_cell(grid_id, environmental_data)
            results.append(result)
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        
        # Thống kê
        total = len(results_df)
        accepted = (results_df['decision'] == 'ACCEPT').sum()
        rejected = total - accepted
        
        logger.info(f"\n=== Kết quả Xác thực ===")
        logger.info(f"Tổng số ô: {total}")
        logger.info(f"Chấp nhận: {accepted} ({accepted/total*100:.1f}%)")
        logger.info(f"Từ chối: {rejected} ({rejected/total*100:.1f}%)")
        
        return results_df


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Model 2: Environmental Validator')
    parser.add_argument('--species-config', required=True, help='File YAML cấu hình loài')
    parser.add_argument('--env-data', required=True, help='File CSV/Parquet dữ liệu môi trường')
    parser.add_argument('--grid-id', help='ID ô lưới cần xác thực (test 1 ô)')
    parser.add_argument('--output', help='File đầu ra (CSV)')
    parser.add_argument('--use-cv', action='store_true', help='Dùng CV cho epsilon')
    
    args = parser.parse_args()
    
    # Khởi tạo validator
    validator = EnvironmentalValidator(
        species_config_path=args.species_config,
        use_cv_epsilon=args.use_cv
    )
    
    # Đọc dữ liệu
    if args.env_data.endswith('.parquet'):
        env_data = pd.read_parquet(args.env_data)
    else:
        env_data = pd.read_csv(args.env_data)
    
    logger.info(f"Đã tải {len(env_data)} records dữ liệu môi trường")
    
    # Test với 1 ô lưới
    if args.grid_id:
        result = validator.validate_grid_cell(args.grid_id, env_data)
        
        print("\n=== Kết quả Xác thực ===")
        print(f"Grid Cell ID: {result['grid_cell_id']}")
        print(f"Species: {result['species_name']}")
        print(f"\nAlpha values:")
        for var, val in result['alpha_dict'].items():
            print(f"  {var}: {val:.4f}")
        print(f"\nEpsilon values:")
        for var, val in result['epsilon_dict'].items():
            print(f"  {var}: {val:.6f}")
        print(f"\nM (instability): {result['M']:.6f}")
        print(f"KQ (final score): {result['KQ']:.6f}")
        print(f"Threshold: [{result['threshold_min']}, {result['threshold_max']}]")
        print(f"\n>>> DECISION: {result['decision']} ({result['reason']}) <<<")
