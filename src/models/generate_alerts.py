"""
Alert generation with threshold calibration for overpricing detection.

Implements the ratio-based alert system (paper Section 4.4, Equation 1):
    R_i = preço_observado / preço_predito ≈ exp(residual_log)

Calibrates threshold τ on validation set at percentiles (P90, P95, P99),
then applies to test set to generate alerts with severity bands:
- Moderate: τ_90 < R_i ≤ τ_95
- High: τ_95 < R_i ≤ τ_99
- Critical: R_i > τ_99

Alerts are saved to database for audit trail and SHAP explainability.
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from datetime import datetime


class AlertGenerator:
    """
    Generates overpricing alerts with calibrated thresholds.
    """
    
    def __init__(self, model_id: str):
        """
        Initialize alert generator.
        
        Args:
            model_id: Identifier for the model generating alerts
                     (e.g., 'rf_tfidf', 'xgb_bert', 'baseline_catmat')
        """
        self.model_id = model_id
        self.thresholds: Optional[Dict[str, float]] = None
        self.calibrated = False
    
    def calibrate_thresholds(self, y_true: np.ndarray, y_pred: np.ndarray,
                            percentiles: List[int] = [90, 95, 99]) -> Dict[str, float]:
        """
        Calibrate alert thresholds on validation set.
        
        Computes price ratios R_i = exp(residual_i) and determines thresholds
        at specified percentiles.
        
        Args:
            y_true: Ground truth log-prices (validation set)
            y_pred: Predicted log-prices (validation set)
            percentiles: Percentile levels for thresholds
        
        Returns:
            Dictionary mapping percentile to threshold value
        """
        print(f"Calibrating thresholds for model: {self.model_id}")
        print(f"Validation set size: {len(y_true)}")
        
        # Compute residuals (log scale)
        residuals = y_true - y_pred
        
        # Price ratios: R_i = observed / predicted ≈ exp(residual)
        price_ratios = np.exp(residuals)
        
        # Compute percentile thresholds
        thresholds = {}
        for p in percentiles:
            threshold = np.percentile(price_ratios, p)
            thresholds[f'p{p}'] = float(threshold)
            print(f"  P{p} threshold: R_i > {threshold:.4f}")
        
        # Statistics
        print(f"\nPrice ratio distribution (validation):")
        print(f"  Mean:   {np.mean(price_ratios):.4f}")
        print(f"  Median: {np.median(price_ratios):.4f}")
        print(f"  Std:    {np.std(price_ratios):.4f}")
        print(f"  Min:    {np.min(price_ratios):.4f}")
        print(f"  Max:    {np.max(price_ratios):.4f}")
        
        self.thresholds = thresholds
        self.calibrated = True
        
        return thresholds
    
    def _classify_severity(self, ratio: float) -> Optional[str]:
        """
        Classify alert severity based on price ratio.
        
        Args:
            ratio: Price ratio R_i
        
        Returns:
            Severity level ('moderate', 'high', 'critical') or None if below threshold
        """
        if not self.calibrated:
            raise ValueError("Thresholds not calibrated. Call calibrate_thresholds() first.")
        
        tau_90 = self.thresholds['p90']
        tau_95 = self.thresholds['p95']
        tau_99 = self.thresholds['p99']
        
        if ratio > tau_99:
            return 'critical'
        elif ratio > tau_95:
            return 'high'
        elif ratio > tau_90:
            return 'moderate'
        else:
            return None
    
    def generate_alerts(self, items: List[Dict], y_true: np.ndarray, 
                       y_pred: np.ndarray) -> pd.DataFrame:
        """
        Generate alerts for items exceeding thresholds.
        
        Args:
            items: Feature dictionaries with item metadata
            y_true: Ground truth log-prices
            y_pred: Predicted log-prices
        
        Returns:
            DataFrame with alert records (only alerted items)
        """
        if not self.calibrated:
            raise ValueError("Thresholds not calibrated")
        
        print(f"\nGenerating alerts for {len(items)} items using {self.model_id}...")
        
        # Compute residuals and ratios
        residuals = y_true - y_pred
        price_ratios = np.exp(residuals)
        
        # Classify alerts
        alerts = []
        
        for i, (item, ratio, residual) in enumerate(zip(items, price_ratios, residuals)):
            severity = self._classify_severity(ratio)
            
            if severity:  # Only store if alerted
                alert = {
                    'item_id': item.get('id'),
                    'model_id': self.model_id,
                    'log_preco_observado': float(y_true[i]),
                    'log_preco_predito': float(y_pred[i]),
                    'residuo_log': float(residual),
                    'razao_preco': float(ratio),
                    'severidade': severity,
                    'limiar_p90': self.thresholds['p90'],
                    'limiar_p95': self.thresholds['p95'],
                    'limiar_p99': self.thresholds['p99'],
                    'descricao_item': item.get('descricao_bruta', '')[:200],
                    'substantivo': item.get('substantivo_canonico'),
                    'catmat_classe': item.get('catmat_codigo_classe'),
                    'valor_observado': float(np.expm1(y_true[i])),  # Back to real price
                    'valor_predito': float(np.expm1(y_pred[i])),
                    'particao': item.get('particao'),
                    'gerado_em': datetime.utcnow().isoformat()
                }
                alerts.append(alert)
        
        df_alerts = pd.DataFrame(alerts)
        
        # Summary by severity
        if len(df_alerts) > 0:
            severity_counts = df_alerts['severidade'].value_counts()
            print(f"\n✓ Generated {len(df_alerts)} alerts:")
            for severity in ['moderate', 'high', 'critical']:
                count = severity_counts.get(severity, 0)
                pct = 100 * count / len(items)
                print(f"  {severity.capitalize():<10}: {count:>6} ({pct:>5.2f}%)")
        else:
            print(f"\n✓ No alerts generated (all items below threshold)")
        
        return df_alerts
    
    def get_top_alerts(self, df_alerts: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        """
        Get top N alerts by price ratio.
        
        Args:
            df_alerts: DataFrame from generate_alerts()
            n: Number of top alerts
        
        Returns:
            DataFrame with top alerts
        """
        return df_alerts.nlargest(n, 'razao_preco')
    
    def save_alerts(self, df_alerts: pd.DataFrame, output_path: str):
        """
        Save alerts to CSV file.
        
        Args:
            df_alerts: DataFrame with alerts
            output_path: Path to save CSV
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df_alerts.to_csv(output_path, index=False)
        print(f"✓ Alerts saved to {output_path}")
    
    def save_thresholds(self, output_path: str):
        """
        Save calibrated thresholds to JSON.
        
        Args:
            output_path: Path to save JSON
        """
        if not self.calibrated:
            raise ValueError("Thresholds not calibrated")
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'model_id': self.model_id,
            'thresholds': self.thresholds,
            'calibrated_at': datetime.utcnow().isoformat()
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✓ Thresholds saved to {output_path}")
    
    @classmethod
    def load_thresholds(cls, path: str) -> 'AlertGenerator':
        """
        Load calibrated thresholds from JSON.
        
        Args:
            path: Path to JSON file
        
        Returns:
            AlertGenerator instance with loaded thresholds
        """
        with open(path, 'r') as f:
            data = json.load(f)
        
        instance = cls(model_id=data['model_id'])
        instance.thresholds = data['thresholds']
        instance.calibrated = True
        
        print(f"✓ Thresholds loaded from {path}")
        print(f"  Model: {instance.model_id}")
        print(f"  P90: {instance.thresholds['p90']:.4f}")
        print(f"  P95: {instance.thresholds['p95']:.4f}")
        print(f"  P99: {instance.thresholds['p99']:.4f}")
        
        return instance


def load_model_predictions(model_path: str, items: List[Dict], 
                          X_text: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load model and generate predictions.
    
    Args:
        model_path: Path to trained model pickle
        items: Feature dictionaries
        X_text: Text vectors
    
    Returns:
        Tuple of (y_true, y_pred)
    """
    # Determine model type from path
    if 'baseline' in model_path:
        from baseline_catmat import CATMATMedianBaseline
        model = CATMATMedianBaseline.load(model_path)
        y_pred = model.predict(items)
    elif 'rf_' in model_path:
        from train_random_forest import RFPricePredictor
        model = RFPricePredictor.load(model_path)
        y_pred = model.predict(items, X_text)
    elif 'xgb_' in model_path:
        from train_xgboost import XGBPricePredictor
        model = XGBPricePredictor.load(model_path)
        y_pred = model.predict(items, X_text)
    else:
        raise ValueError(f"Unknown model type: {model_path}")
    
    # Extract ground truth
    y_true = np.array([item['log_preco_normalizado'] for item in items])
    
    return y_true, y_pred


def load_features_by_partition(features_path: str) -> Dict[str, List[Dict]]:
    """Load features partitioned by train/val/test."""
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


def generate_alerts_pipeline(features_path: str, vectors_dir: str,
                            models_dir: str, output_dir: str,
                            model_name: str = 'xgb_bert') -> pd.DataFrame:
    """
    Complete alert generation pipeline.
    
    Args:
        features_path: Path to features.jsonl.gz
        vectors_dir: Directory with text vectors
        models_dir: Directory with trained models
        output_dir: Output directory for alerts
        model_name: Model to use ('baseline_catmat', 'rf_tfidf', 'rf_bert', 'xgb_tfidf', 'xgb_bert')
    
    Returns:
        DataFrame with all alerts
    """
    print(f"{'='*60}")
    print(f"ALERT GENERATION: {model_name.upper()}")
    print(f"{'='*60}\n")
    
    # Load features
    partitions = load_features_by_partition(features_path)
    
    # Load vectors (only for ML models)
    X_vectors = {}
    if model_name != 'baseline_catmat':
        vectors_path = Path(vectors_dir)
        vector_type = 'tfidf' if 'tfidf' in model_name else 'bert'
        
        print(f"Loading {vector_type.upper()} vectors...")
        if vector_type == 'tfidf':
            from scipy import sparse
            X_vectors['val'] = sparse.load_npz(vectors_path / 'X_tfidf_val.npz')
            X_vectors['test'] = sparse.load_npz(vectors_path / 'X_tfidf_test.npz')
        else:
            X_vectors['val'] = np.load(vectors_path / 'X_bert_val.npy')
            X_vectors['test'] = np.load(vectors_path / 'X_bert_test.npy')
        print(f"  Vectors loaded: {X_vectors['val'].shape}")
    
    # Load model and predict
    model_path = Path(models_dir) / f'{model_name}.pkl'
    print(f"\nLoading model: {model_path}")
    
    # Get predictions for validation (calibration) and test sets
    y_true_val, y_pred_val = load_model_predictions(
        str(model_path),
        partitions['val'],
        X_vectors.get('val')
    )
    
    y_true_test, y_pred_test = load_model_predictions(
        str(model_path),
        partitions['test'],
        X_vectors.get('test')
    )
    
    # Initialize alert generator
    alert_gen = AlertGenerator(model_id=model_name)
    
    # Calibrate on validation set
    print(f"\n{'='*60}")
    print("THRESHOLD CALIBRATION (validation set)")
    print(f"{'='*60}")
    thresholds = alert_gen.calibrate_thresholds(y_true_val, y_pred_val)
    
    # Generate alerts on test set
    print(f"\n{'='*60}")
    print("ALERT GENERATION (test set)")
    print(f"{'='*60}")
    df_alerts = alert_gen.generate_alerts(partitions['test'], y_true_test, y_pred_test)
    
    # Save outputs
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save thresholds
    alert_gen.save_thresholds(str(output_path / f'{model_name}_thresholds.json'))
    
    # Save alerts
    if len(df_alerts) > 0:
        alert_gen.save_alerts(df_alerts, str(output_path / f'{model_name}_alerts.csv'))
        
        # Save top alerts for inspection
        top_alerts = alert_gen.get_top_alerts(df_alerts, n=20)
        alert_gen.save_alerts(top_alerts, str(output_path / f'{model_name}_top20_alerts.csv'))
        print(f"✓ Top 20 alerts saved to {output_path / f'{model_name}_top20_alerts.csv'}")
    
    return df_alerts


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate overpricing alerts')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz')
    parser.add_argument('--vectors', default='data/processed')
    parser.add_argument('--models', default='models')
    parser.add_argument('--output', default='reports')
    parser.add_argument('--model', default='xgb_bert',
                       choices=['baseline_catmat', 'rf_tfidf', 'rf_bert', 'xgb_tfidf', 'xgb_bert'],
                       help='Model to use for alert generation')
    args = parser.parse_args()
    
    df_alerts = generate_alerts_pipeline(
        features_path=args.features,
        vectors_dir=args.vectors,
        models_dir=args.models,
        output_dir=args.output,
        model_name=args.model
    )
    
    # Summary
    print(f"\n{'='*60}")
    print("ALERT GENERATION COMPLETE")
    print(f"{'='*60}")
    
    if len(df_alerts) > 0:
        print(f"\nTotal alerts: {len(df_alerts)}")
        print(f"\nTop 5 most overpriced items:")
        print(df_alerts.nlargest(5, 'razao_preco')[
            ['razao_preco', 'severidade', 'substantivo', 'valor_observado', 'valor_predito']
        ].to_string(index=False))
    
    print(f"\n{'='*60}")
