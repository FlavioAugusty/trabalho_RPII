"""
CATMAT median baseline predictor.

Implements the current auditor practice: predict price as the median
of items in the same CATMAT category.

This serves as the primary baseline that ML models must beat to demonstrate value.
Per paper Section 4.5, this represents the status quo for price reference estimation.

Strategy:
- Group training items by codigo_catmat (4-digit class)
- Compute median log(1+price) per group
- For validation/test items, predict using their CATMAT group's median
- Fallback to global median if CATMAT code not seen in training
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd


class CATMATMedianBaseline:
    """
    Baseline predictor using CATMAT category medians.
    """
    
    def __init__(self):
        """Initialize baseline predictor."""
        self.catmat_medians: Dict[str, float] = {}
        self.global_median: Optional[float] = None
        self.fitted = False
    
    def fit(self, items: List[Dict]):
        """
        Fit baseline by computing median log-price per CATMAT category.
        
        Args:
            items: List of training feature dictionaries
        """
        print(f"Fitting CATMAT median baseline on {len(items)} training items...")
        
        # Group by CATMAT class
        catmat_groups = defaultdict(list)
        all_log_prices = []
        
        for item in items:
            catmat_code = item.get('catmat_codigo_classe', '')
            log_price = item.get('log_preco_normalizado')
            
            if log_price is not None:
                all_log_prices.append(log_price)
                
                if catmat_code:
                    catmat_groups[catmat_code].append(log_price)
        
        # Compute medians
        for catmat_code, prices in catmat_groups.items():
            self.catmat_medians[catmat_code] = float(np.median(prices))
        
        # Global median as fallback
        self.global_median = float(np.median(all_log_prices)) if all_log_prices else 0.0
        
        self.fitted = True
        
        print(f"✓ Baseline fitted:")
        print(f"  CATMAT categories: {len(self.catmat_medians)}")
        print(f"  Global median: {self.global_median:.4f}")
        
        # Coverage stats
        items_with_catmat = sum(1 for item in items if item.get('catmat_codigo_classe') in self.catmat_medians)
        coverage = 100 * items_with_catmat / len(items) if items else 0
        print(f"  Training coverage: {coverage:.1f}%")
    
    def predict(self, items: List[Dict]) -> np.ndarray:
        """
        Predict log-prices using CATMAT medians.
        
        Args:
            items: List of feature dictionaries
        
        Returns:
            Array of predictions (log scale)
        """
        if not self.fitted:
            raise ValueError("Baseline not fitted. Call fit() first.")
        
        predictions = []
        
        for item in items:
            catmat_code = item.get('catmat_codigo_classe', '')
            
            # Use CATMAT median if available, else global median
            if catmat_code and catmat_code in self.catmat_medians:
                pred = self.catmat_medians[catmat_code]
            else:
                pred = self.global_median
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, items: List[Dict], partition_name: str = 'validation') -> Dict:
        """
        Evaluate baseline on a dataset.
        
        Args:
            items: List of feature dictionaries with ground truth
            partition_name: Name for reporting (e.g., 'validation', 'test')
        
        Returns:
            Dictionary with metrics
        """
        print(f"\nEvaluating CATMAT baseline on {partition_name} set ({len(items)} items)...")
        
        # Get predictions and ground truth
        y_pred = self.predict(items)
        y_true = np.array([item.get('log_preco_normalizado', 0.0) for item in items])
        
        # Compute metrics (log scale)
        mae_log = mean_absolute_error(y_true, y_pred)
        rmse_log = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Residuals
        residuals = y_true - y_pred
        
        # Coverage: % items with CATMAT match
        catmat_matches = sum(
            1 for item in items 
            if item.get('catmat_codigo_classe', '') in self.catmat_medians
        )
        coverage = 100 * catmat_matches / len(items) if items else 0
        
        # Price ratio statistics (for alert calibration)
        # R_i = exp(residual) ≈ observed / predicted
        price_ratios = np.exp(residuals)
        
        metrics = {
            'partition': partition_name,
            'n_items': len(items),
            'mae_log': float(mae_log),
            'rmse_log': float(rmse_log),
            'coverage_pct': float(coverage),
            'residual_mean': float(np.mean(residuals)),
            'residual_std': float(np.std(residuals)),
            'residual_median': float(np.median(residuals)),
            'price_ratio_mean': float(np.mean(price_ratios)),
            'price_ratio_median': float(np.median(price_ratios)),
            'price_ratio_std': float(np.std(price_ratios)),
            'price_ratio_p90': float(np.percentile(price_ratios, 90)),
            'price_ratio_p95': float(np.percentile(price_ratios, 95)),
            'price_ratio_p99': float(np.percentile(price_ratios, 99))
        }
        
        print(f"✓ Evaluation complete:")
        print(f"  MAE (log):  {metrics['mae_log']:.4f}")
        print(f"  RMSE (log): {metrics['rmse_log']:.4f}")
        print(f"  Coverage:   {metrics['coverage_pct']:.1f}%")
        print(f"  Median ratio (R_i): {metrics['price_ratio_median']:.3f}")
        
        return metrics
    
    def get_catmat_stats(self) -> pd.DataFrame:
        """
        Get statistics per CATMAT category.
        
        Returns:
            DataFrame with CATMAT code, median price, and item count
        """
        if not self.fitted:
            raise ValueError("Baseline not fitted")
        
        # Note: item counts would require storing during fit
        # For now, just return medians
        data = [
            {'catmat_code': code, 'median_log_price': median}
            for code, median in self.catmat_medians.items()
        ]
        
        df = pd.DataFrame(data).sort_values('median_log_price', ascending=False)
        return df
    
    def save(self, path: str):
        """
        Save fitted baseline to disk.
        
        Args:
            path: Path to save pickle file
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'catmat_medians': self.catmat_medians,
                'global_median': self.global_median
            }, f)
        
        print(f"✓ Baseline saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'CATMATMedianBaseline':
        """
        Load fitted baseline from disk.
        
        Args:
            path: Path to pickle file
        
        Returns:
            Loaded baseline instance
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.catmat_medians = data['catmat_medians']
        instance.global_median = data['global_median']
        instance.fitted = True
        
        print(f"✓ Baseline loaded from {path}")
        print(f"  CATMAT categories: {len(instance.catmat_medians)}")
        
        return instance


def load_features_by_partition(features_path: str) -> Dict[str, List[Dict]]:
    """
    Load features partitioned by train/val/test.
    
    Args:
        features_path: Path to features.jsonl.gz
    
    Returns:
        Dictionary mapping partition name to feature list
    """
    print(f"Loading features from {features_path}...")
    
    partitions = {'train': [], 'val': [], 'test': []}
    
    with gzip.open(features_path, 'rt', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            partition = item.get('particao')
            if partition in partitions:
                partitions[partition].append(item)
    
    for partition, items in partitions.items():
        print(f"  {partition}: {len(items):,} items")
    
    return partitions


def train_and_evaluate_baseline(features_path: str, output_dir: str) -> Dict:
    """
    Complete baseline training and evaluation pipeline.
    
    Args:
        features_path: Path to features.jsonl.gz
        output_dir: Directory to save baseline model and results
    
    Returns:
        Dictionary with metrics for all partitions
    """
    # Load features
    partitions = load_features_by_partition(features_path)
    
    # Initialize and fit baseline
    print(f"\n{'='*60}")
    print("FITTING CATMAT MEDIAN BASELINE")
    print(f"{'='*60}")
    
    baseline = CATMATMedianBaseline()
    baseline.fit(partitions['train'])
    
    # Evaluate on all partitions
    print(f"\n{'='*60}")
    print("EVALUATION")
    print(f"{'='*60}")
    
    all_metrics = {}
    
    for partition_name in ['train', 'val', 'test']:
        metrics = baseline.evaluate(partitions[partition_name], partition_name)
        all_metrics[partition_name] = metrics
    
    # Save baseline
    print(f"\n{'='*60}")
    print("SAVING OUTPUTS")
    print(f"{'='*60}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    baseline_path = output_path / 'baseline_catmat.pkl'
    baseline.save(str(baseline_path))
    
    # Save metrics
    metrics_path = output_path / 'baseline_catmat_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"✓ Metrics saved to {metrics_path}")
    
    # Save CATMAT stats
    catmat_stats = baseline.get_catmat_stats()
    stats_path = output_path / 'baseline_catmat_stats.csv'
    catmat_stats.to_csv(stats_path, index=False)
    print(f"✓ CATMAT stats saved to {stats_path}")
    
    return all_metrics


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Train and evaluate CATMAT median baseline')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz',
                       help='Path to features file')
    parser.add_argument('--output-dir', default='models',
                       help='Output directory for baseline model')
    args = parser.parse_args()
    
    if not Path(args.features).exists():
        print(f"❌ Features file not found: {args.features}")
        print("   Run feature engineering first:")
        print("   python scripts/run_feature_engineering.py")
        sys.exit(1)
    
    print(f"{'='*60}")
    print("CATMAT MEDIAN BASELINE")
    print(f"{'='*60}")
    print(f"Features:   {args.features}")
    print(f"Output dir: {args.output_dir}")
    print()
    
    all_metrics = train_and_evaluate_baseline(args.features, args.output_dir)
    
    # Summary
    print(f"\n{'='*60}")
    print("BASELINE PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    
    print(f"\n{'Partition':<10} {'MAE (log)':<12} {'RMSE (log)':<12} {'Coverage':<10} {'R_i median':<12}")
    print("-" * 60)
    
    for partition in ['train', 'val', 'test']:
        m = all_metrics[partition]
        print(f"{partition:<10} {m['mae_log']:<12.4f} {m['rmse_log']:<12.4f} "
              f"{m['coverage_pct']:<10.1f} {m['price_ratio_median']:<12.3f}")
    
    print(f"\nPrice ratio percentiles (validation set):")
    val_metrics = all_metrics['val']
    print(f"  P90: {val_metrics['price_ratio_p90']:.3f}")
    print(f"  P95: {val_metrics['price_ratio_p95']:.3f}")
    print(f"  P99: {val_metrics['price_ratio_p99']:.3f}")
    
    print(f"\n{'='*60}")
    print("NOTE: ML models (RF/XGBoost) must beat this baseline to demonstrate value")
    print(f"{'='*60}")
