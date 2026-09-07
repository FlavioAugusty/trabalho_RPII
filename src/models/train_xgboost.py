"""
XGBoost regression models for overpricing detection.

Trains two XGBoost models (part of 2×2 factorial design):
- XGB_TFIDF: XGBoost with TF-IDF character n-gram features
- XGB_BERT: XGBoost with BERTimbau embeddings

Both models concatenate text vectors with tabular features (same as RF).

Hyperparameters per paper methodology:
- n_estimators=300 (with early stopping)
- max_depth=6
- learning_rate=0.05
- subsample=0.8
- colsample_bytree=0.8
- early_stopping_rounds=50

Target: log(1 + valor_unitario_normalizado)
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy import sparse
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd


class XGBPricePredictor:
    """
    XGBoost price predictor with text + tabular features.
    """
    
    def __init__(self, n_estimators: int = 300, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, early_stopping_rounds: int = 50,
                 random_state: int = 42):
        """
        Initialize XGBoost predictor.
        
        Args:
            n_estimators: Maximum number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns
            early_stopping_rounds: Stop if no improvement for N rounds
            random_state: Random seed
        """
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            tree_method='hist',  # Faster histogram-based
            random_state=random_state,
            n_jobs=-1
        )
        
        self.early_stopping_rounds = early_stopping_rounds
        self.best_iteration = None
        
        # Label encoders (same as RF)
        self.catmat_encoder = LabelEncoder()
        self.orgao_encoder = LabelEncoder()
        
        self.fitted = False
    
    def _build_tabular_features(self, items: List[Dict], fit: bool = False) -> np.ndarray:
        """
        Build tabular feature matrix (identical to RF).
        
        Args:
            items: Feature dictionaries
            fit: Whether to fit encoders
        
        Returns:
            Dense array (n_samples, n_tabular_features)
        """
        features = []
        
        for item in items:
            # Quantidade (log-transformed)
            qtd = item.get('quantidade_contratada', 1.0)
            log_qtd = np.log1p(qtd) if qtd > 0 else 0.0
            
            # CATMAT
            catmat = item.get('catmat_codigo_classe', 'UNKNOWN')
            
            # Orgao (base CNPJ)
            cnpj = item.get('orgao_cnpj', '')
            orgao_base = cnpj[:8] if cnpj else 'UNKNOWN'
            
            # Temporal
            mes = item.get('mes_homologacao', '2025-05')
            try:
                year, month = map(int, mes.split('-'))
                mes_ordinal = (year - 2025) * 12 + (month - 5)
            except:
                mes_ordinal = 0
            
            features.append({
                'log_quantidade': log_qtd,
                'catmat': catmat,
                'orgao': orgao_base,
                'mes_ordinal': mes_ordinal
            })
        
        # Encode categoricals
        catmat_values = [f['catmat'] for f in features]
        orgao_values = [f['orgao'] for f in features]
        
        if fit:
            catmat_encoded = self.catmat_encoder.fit_transform(catmat_values)
            orgao_encoded = self.orgao_encoder.fit_transform(orgao_values)
        else:
            # Handle unseen categories
            catmat_encoded = []
            for cat in catmat_values:
                if cat in self.catmat_encoder.classes_:
                    catmat_encoded.append(self.catmat_encoder.transform([cat])[0])
                else:
                    catmat_encoded.append(-1)
            catmat_encoded = np.array(catmat_encoded)
            
            orgao_encoded = []
            for org in orgao_values:
                if org in self.orgao_encoder.classes_:
                    orgao_encoded.append(self.orgao_encoder.transform([org])[0])
                else:
                    orgao_encoded.append(-1)
            orgao_encoded = np.array(orgao_encoded)
        
        # Build matrix
        X_tabular = np.column_stack([
            [f['log_quantidade'] for f in features],
            catmat_encoded,
            orgao_encoded,
            [f['mes_ordinal'] for f in features]
        ])
        
        return X_tabular
    
    def fit(self, items_train: List[Dict], X_text_train: np.ndarray,
           items_val: Optional[List[Dict]] = None, X_text_val: Optional[np.ndarray] = None):
        """
        Fit XGBoost model with early stopping on validation set.
        
        Args:
            items_train: Training feature dictionaries
            X_text_train: Training text vectors
            items_val: Validation features (for early stopping)
            X_text_val: Validation text vectors
        """
        print(f"Fitting XGBoost on {len(items_train)} training samples...")
        
        # Build tabular features
        X_tabular_train = self._build_tabular_features(items_train, fit=True)
        
        # Concatenate text + tabular
        if sparse.issparse(X_text_train):
            X_text_train = X_text_train.toarray()
        
        X_train = np.hstack([X_text_train, X_tabular_train])
        y_train = np.array([item['log_preco_normalizado'] for item in items_train])
        
        print(f"Feature matrix shape: {X_train.shape}")
        print(f"  Text features: {X_text_train.shape[1]}")
        print(f"  Tabular features: {X_tabular_train.shape[1]}")
        
        # Prepare eval set for early stopping
        eval_set = []
        if items_val is not None and X_text_val is not None:
            X_tabular_val = self._build_tabular_features(items_val, fit=False)
            
            if sparse.issparse(X_text_val):
                X_text_val = X_text_val.toarray()
            
            X_val = np.hstack([X_text_val, X_tabular_val])
            y_val = np.array([item['log_preco_normalizado'] for item in items_val])
            
            eval_set = [(X_val, y_val)]
            print(f"Validation set: {X_val.shape}")
        
        print()
        
        # Train with early stopping
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set if eval_set else None,
            early_stopping_rounds=self.early_stopping_rounds if eval_set else None,
            verbose=True
        )
        
        self.fitted = True
        
        # Store best iteration
        if hasattr(self.model, 'best_iteration'):
            self.best_iteration = self.model.best_iteration
            print(f"\n✓ Training complete (best iteration: {self.best_iteration})")
        else:
            print(f"\n✓ Training complete")
    
    def predict(self, items: List[Dict], X_text: np.ndarray) -> np.ndarray:
        """
        Predict log-prices.
        
        Args:
            items: Feature dictionaries
            X_text: Text vectors
        
        Returns:
            Predictions (log scale)
        """
        if not self.fitted:
            raise ValueError("Model not fitted")
        
        # Build features
        X_tabular = self._build_tabular_features(items, fit=False)
        
        if sparse.issparse(X_text):
            X_text = X_text.toarray()
        
        X = np.hstack([X_text, X_tabular])
        
        # Predict
        y_pred = self.model.predict(X)
        
        return y_pred
    
    def evaluate(self, items: List[Dict], X_text: np.ndarray, partition_name: str = 'validation') -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            items: Feature dictionaries with ground truth
            X_text: Text vectors
            partition_name: Name for reporting
        
        Returns:
            Metrics dictionary
        """
        print(f"\nEvaluating XGBoost on {partition_name} set ({len(items)} items)...")
        
        # Predict
        y_pred = self.predict(items, X_text)
        y_true = np.array([item['log_preco_normalizado'] for item in items])
        
        # Metrics
        mae_log = mean_absolute_error(y_true, y_pred)
        rmse_log = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Residuals and ratios
        residuals = y_true - y_pred
        price_ratios = np.exp(residuals)
        
        metrics = {
            'partition': partition_name,
            'n_items': len(items),
            'mae_log': float(mae_log),
            'rmse_log': float(rmse_log),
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
        print(f"  Median ratio: {metrics['price_ratio_median']:.3f}")
        
        return metrics
    
    def get_feature_importance(self, text_feature_names: List[str]) -> pd.DataFrame:
        """
        Get feature importances from XGBoost.
        
        Args:
            text_feature_names: Names of text features
        
        Returns:
            DataFrame with features and importances
        """
        if not self.fitted:
            raise ValueError("Model not fitted")
        
        # XGBoost importance (gain by default)
        importances = self.model.feature_importances_
        
        # Build feature names
        feature_names = text_feature_names + ['log_quantidade', 'catmat_encoded', 'orgao_encoded', 'mes_ordinal']
        
        # Safety truncation
        min_len = min(len(feature_names), len(importances))
        feature_names = feature_names[:min_len]
        importances = importances[:min_len]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return df
    
    def save(self, path: str):
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'catmat_encoder': self.catmat_encoder,
                'orgao_encoder': self.orgao_encoder,
                'best_iteration': self.best_iteration
            }, f)
        
        print(f"✓ Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'XGBPricePredictor':
        """Load model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.model = data['model']
        instance.catmat_encoder = data['catmat_encoder']
        instance.orgao_encoder = data['orgao_encoder']
        instance.best_iteration = data.get('best_iteration')
        instance.fitted = True
        
        print(f"✓ Model loaded from {path}")
        if instance.best_iteration:
            print(f"  Best iteration: {instance.best_iteration}")
        
        return instance


def load_features_by_partition(features_path: str) -> Dict[str, List[Dict]]:
    """Load and partition features."""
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


def train_xgb_models(features_path: str, vectors_dir: str, output_dir: str) -> Dict:
    """
    Train XGB_TFIDF and XGB_BERT models.
    
    Args:
        features_path: Path to features.jsonl.gz
        vectors_dir: Directory with TF-IDF and BERT vectors
        output_dir: Output directory for models
    
    Returns:
        Dictionary with all metrics
    """
    # Load features
    partitions = load_features_by_partition(features_path)
    
    # Load text vectors
    print(f"\nLoading text vectors from {vectors_dir}...")
    vectors_path = Path(vectors_dir)
    
    # TF-IDF
    X_tfidf_train = sparse.load_npz(vectors_path / 'X_tfidf_train.npz')
    X_tfidf_val = sparse.load_npz(vectors_path / 'X_tfidf_val.npz')
    X_tfidf_test = sparse.load_npz(vectors_path / 'X_tfidf_test.npz')
    print(f"  TF-IDF loaded: {X_tfidf_train.shape}")
    
    # BERT
    X_bert_train = np.load(vectors_path / 'X_bert_train.npy')
    X_bert_val = np.load(vectors_path / 'X_bert_val.npy')
    X_bert_test = np.load(vectors_path / 'X_bert_test.npy')
    print(f"  BERT loaded: {X_bert_train.shape}")
    
    all_metrics = {}
    
    # Train XGB_TFIDF
    print(f"\n{'='*60}")
    print("TRAINING XGB_TFIDF")
    print(f"{'='*60}")
    
    xgb_tfidf = XGBPricePredictor()
    xgb_tfidf.fit(
        items_train=partitions['train'],
        X_text_train=X_tfidf_train,
        items_val=partitions['val'],
        X_text_val=X_tfidf_val
    )
    
    for partition_name, X_tfidf in [('train', X_tfidf_train), ('val', X_tfidf_val), ('test', X_tfidf_test)]:
        metrics = xgb_tfidf.evaluate(partitions[partition_name], X_tfidf, partition_name)
        all_metrics[f'xgb_tfidf_{partition_name}'] = metrics
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    xgb_tfidf.save(str(output_path / 'xgb_tfidf.pkl'))
    
    # Train XGB_BERT
    print(f"\n{'='*60}")
    print("TRAINING XGB_BERT")
    print(f"{'='*60}")
    
    xgb_bert = XGBPricePredictor()
    xgb_bert.fit(
        items_train=partitions['train'],
        X_text_train=X_bert_train,
        items_val=partitions['val'],
        X_text_val=X_bert_val
    )
    
    for partition_name, X_bert in [('train', X_bert_train), ('val', X_bert_val), ('test', X_bert_test)]:
        metrics = xgb_bert.evaluate(partitions[partition_name], X_bert, partition_name)
        all_metrics[f'xgb_bert_{partition_name}'] = metrics
    
    # Save
    xgb_bert.save(str(output_path / 'xgb_bert.pkl'))
    
    # Save metrics
    metrics_path = output_path / 'xgb_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n✓ Metrics saved to {metrics_path}")
    
    return all_metrics


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Train XGBoost models')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz')
    parser.add_argument('--vectors', default='data/processed')
    parser.add_argument('--output', default='models')
    args = parser.parse_args()
    
    print(f"{'='*60}")
    print("XGBOOST TRAINING")
    print(f"{'='*60}")
    
    all_metrics = train_xgb_models(args.features, args.vectors, args.output)
    
    # Summary
    print(f"\n{'='*60}")
    print("XGB PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"\n{'Model':<15} {'Partition':<10} {'MAE (log)':<12} {'RMSE (log)':<12} {'R_i median':<12}")
    print("-" * 65)
    
    for model in ['xgb_tfidf', 'xgb_bert']:
        for partition in ['val', 'test']:
            key = f'{model}_{partition}'
            if key in all_metrics:
                m = all_metrics[key]
                print(f"{model:<15} {partition:<10} {m['mae_log']:<12.4f} {m['rmse_log']:<12.4f} {m['price_ratio_median']:<12.3f}")
    
    print(f"\n{'='*60}")
