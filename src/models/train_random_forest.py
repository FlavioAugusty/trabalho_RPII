"""
Random Forest regression models for overpricing detection.

Trains two RF models (part of 2×2 factorial design):
- RF_TFIDF: Random Forest with TF-IDF character n-gram features
- RF_BERT: Random Forest with BERTimbau embeddings

Both models concatenate text vectors with tabular features:
- Text: TF-IDF (10k-dim sparse) or BERT (768-dim dense)
- Tabular: quantidade, catmat (encoded), orgao (encoded), temporal

Hyperparameters per paper methodology:
- n_estimators=200
- max_depth=20
- min_samples_split=10
- n_jobs=-1 (parallel)

Target: log(1 + valor_unitario_normalizado)
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
from tqdm import tqdm


class RFPricePredictor:
    """
    Random Forest price predictor with text + tabular features.
    """
    
    def __init__(self, n_estimators: int = 200, max_depth: int = 20,
                 min_samples_split: int = 10, random_state: int = 42):
        """
        Initialize RF predictor.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split
            random_state: Random seed for reproducibility
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            n_jobs=-1,  # Use all cores
            random_state=random_state,
            verbose=1
        )
        
        # Label encoders for categorical features
        self.catmat_encoder = LabelEncoder()
        self.orgao_encoder = LabelEncoder()
        
        self.fitted = False
    
    def _build_tabular_features(self, items: List[Dict], fit: bool = False) -> np.ndarray:
        """
        Build tabular feature matrix.
        
        Features:
        - quantidade_contratada (log-transformed)
        - catmat_codigo_classe (label encoded)
        - orgao_cnpj (label encoded, first 8 digits = base CNPJ)
        - mes_homologacao (ordinal: months since start)
        
        Args:
            items: List of feature dictionaries
            fit: Whether to fit encoders (True for training only)
        
        Returns:
            Dense numpy array (n_samples, n_tabular_features)
        """
        features = []
        
        for item in items:
            # Quantidade (log-transformed, handle 0)
            qtd = item.get('quantidade_contratada', 1.0)
            log_qtd = np.log1p(qtd) if qtd > 0 else 0.0
            
            # CATMAT class
            catmat = item.get('catmat_codigo_classe', 'UNKNOWN')
            
            # Orgao (use base CNPJ - first 8 digits)
            cnpj = item.get('orgao_cnpj', '')
            orgao_base = cnpj[:8] if cnpj else 'UNKNOWN'
            
            # Temporal (months since 2025-05)
            mes = item.get('mes_homologacao', '2025-05')
            try:
                year, month = map(int, mes.split('-'))
                mes_ordinal = (year - 2025) * 12 + (month - 5)  # Months since 2025-05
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
                    catmat_encoded.append(-1)  # Unseen category marker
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
    
    def fit(self, items: List[Dict], X_text: np.ndarray):
        """
        Fit RF model on training data.
        
        Args:
            items: List of training feature dictionaries
            X_text: Text vectors (TF-IDF sparse or BERT dense), shape (n_samples, n_text_features)
        """
        print(f"Fitting Random Forest on {len(items)} training samples...")
        
        # Build tabular features
        X_tabular = self._build_tabular_features(items, fit=True)
        
        # Concatenate text + tabular
        # Handle sparse TF-IDF
        if sparse.issparse(X_text):
            X_text_dense = X_text.toarray()
        else:
            X_text_dense = X_text
        
        X = np.hstack([X_text_dense, X_tabular])
        
        # Extract target
        y = np.array([item['log_preco_normalizado'] for item in items])
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"  Text features: {X_text.shape[1]}")
        print(f"  Tabular features: {X_tabular.shape[1]}")
        print(f"Target shape: {y.shape}")
        print()
        
        # Train
        self.model.fit(X, y)
        self.fitted = True
        
        # OOB score if available
        if hasattr(self.model, 'oob_score_'):
            print(f"✓ Training complete (OOB score: {self.model.oob_score_:.4f})")
        else:
            print(f"✓ Training complete")
    
    def predict(self, items: List[Dict], X_text: np.ndarray) -> np.ndarray:
        """
        Predict log-prices.
        
        Args:
            items: List of feature dictionaries
            X_text: Text vectors
        
        Returns:
            Predictions (log scale)
        """
        if not self.fitted:
            raise ValueError("Model not fitted")
        
        # Build tabular features (no fitting)
        X_tabular = self._build_tabular_features(items, fit=False)
        
        # Concatenate
        if sparse.issparse(X_text):
            X_text_dense = X_text.toarray()
        else:
            X_text_dense = X_text
        
        X = np.hstack([X_text_dense, X_tabular])
        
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
        print(f"\nEvaluating Random Forest on {partition_name} set ({len(items)} items)...")
        
        # Predict
        y_pred = self.predict(items, X_text)
        y_true = np.array([item['log_preco_normalizado'] for item in items])
        
        # Metrics (log scale)
        mae_log = mean_absolute_error(y_true, y_pred)
        rmse_log = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Residuals
        residuals = y_true - y_pred
        
        # Price ratios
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
        Get feature importances.
        
        Args:
            text_feature_names: Names of text features (for labeling)
        
        Returns:
            DataFrame with feature names and importances
        """
        if not self.fitted:
            raise ValueError("Model not fitted")
        
        importances = self.model.feature_importances_
        
        # Build feature names
        n_text = len(text_feature_names)
        feature_names = text_feature_names + ['log_quantidade', 'catmat_encoded', 'orgao_encoded', 'mes_ordinal']
        
        # Truncate if mismatch (shouldn't happen, but safety)
        if len(feature_names) > len(importances):
            feature_names = feature_names[:len(importances)]
        elif len(importances) > len(feature_names):
            importances = importances[:len(feature_names)]
        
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
                'orgao_encoder': self.orgao_encoder
            }, f)
        
        print(f"✓ Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'RFPricePredictor':
        """Load model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.model = data['model']
        instance.catmat_encoder = data['catmat_encoder']
        instance.orgao_encoder = data['orgao_encoder']
        instance.fitted = True
        
        print(f"✓ Model loaded from {path}")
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


def train_rf_models(features_path: str, vectors_dir: str, output_dir: str) -> Dict:
    """
    Train RF_TFIDF and RF_BERT models.
    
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
    
    # TF-IDF (sparse)
    X_tfidf_train = sparse.load_npz(vectors_path / 'X_tfidf_train.npz')
    X_tfidf_val = sparse.load_npz(vectors_path / 'X_tfidf_val.npz')
    X_tfidf_test = sparse.load_npz(vectors_path / 'X_tfidf_test.npz')
    print(f"  TF-IDF loaded: {X_tfidf_train.shape}")
    
    # BERT (dense)
    X_bert_train = np.load(vectors_path / 'X_bert_train.npy')
    X_bert_val = np.load(vectors_path / 'X_bert_val.npy')
    X_bert_test = np.load(vectors_path / 'X_bert_test.npy')
    print(f"  BERT loaded: {X_bert_train.shape}")
    
    all_metrics = {}
    
    # Train RF_TFIDF
    print(f"\n{'='*60}")
    print("TRAINING RF_TFIDF")
    print(f"{'='*60}")
    
    rf_tfidf = RFPricePredictor()
    rf_tfidf.fit(partitions['train'], X_tfidf_train)
    
    for partition_name, X_tfidf in [('train', X_tfidf_train), ('val', X_tfidf_val), ('test', X_tfidf_test)]:
        metrics = rf_tfidf.evaluate(partitions[partition_name], X_tfidf, partition_name)
        all_metrics[f'rf_tfidf_{partition_name}'] = metrics
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    rf_tfidf.save(str(output_path / 'rf_tfidf.pkl'))
    
    # Train RF_BERT
    print(f"\n{'='*60}")
    print("TRAINING RF_BERT")
    print(f"{'='*60}")
    
    rf_bert = RFPricePredictor()
    rf_bert.fit(partitions['train'], X_bert_train)
    
    for partition_name, X_bert in [('train', X_bert_train), ('val', X_bert_val), ('test', X_bert_test)]:
        metrics = rf_bert.evaluate(partitions[partition_name], X_bert, partition_name)
        all_metrics[f'rf_bert_{partition_name}'] = metrics
    
    # Save
    rf_bert.save(str(output_path / 'rf_bert.pkl'))
    
    # Save metrics
    metrics_path = output_path / 'rf_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n✓ Metrics saved to {metrics_path}")
    
    return all_metrics


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Random Forest models')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz')
    parser.add_argument('--vectors', default='data/processed')
    parser.add_argument('--output', default='models')
    args = parser.parse_args()
    
    print(f"{'='*60}")
    print("RANDOM FOREST TRAINING")
    print(f"{'='*60}")
    
    all_metrics = train_rf_models(args.features, args.vectors, args.output)
    
    # Summary
    print(f"\n{'='*60}")
    print("RF PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"\n{'Model':<15} {'Partition':<10} {'MAE (log)':<12} {'RMSE (log)':<12} {'R_i median':<12}")
    print("-" * 65)
    
    for model in ['rf_tfidf', 'rf_bert']:
        for partition in ['val', 'test']:
            key = f'{model}_{partition}'
            if key in all_metrics:
                m = all_metrics[key]
                print(f"{model:<15} {partition:<10} {m['mae_log']:<12.4f} {m['rmse_log']:<12.4f} {m['price_ratio_median']:<12.3f}")
    
    print(f"\n{'='*60}")
