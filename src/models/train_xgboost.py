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

from models.metrics import stack_features as _stack_features
from models.tabular import FEATURE_NAMES as TABULAR_FEATURE_NAMES
from models.tabular import TabularEncoder
import pandas as pd


class XGBPricePredictor:
    """
    XGBoost price predictor with text + tabular features.
    """
    
    def __init__(self, n_estimators: int = 300, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, early_stopping_rounds: int = 50,
                 objective: str = 'reg:squarederror',
                 eval_metric: str = None,
                 random_state: int = 42,
                 tabular=None):
        """
        Initialize XGBoost predictor.
        
        Args:
            n_estimators: Maximum number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns
            early_stopping_rounds: Stop if no improvement for N rounds
            objective: Funcao de perda. Duas opcoes relevantes aqui:
                'reg:squarederror'  -- minimiza erro QUADRATICO (L2)
                'reg:absoluteerror' -- minimiza erro ABSOLUTO (L1)
                Essa escolha nao e cosmetica. A baseline por familia prediz a
                MEDIANA do grupo, que e o preditor constante otimo em L1; logo
                ela tende a ganhar em MAE por construcao. Comparar um modelo
                treinado em L2 contra ela usando MAE mistura dois efeitos:
                o do modelo e o do descasamento entre perda e metrica. Treinar
                com 'reg:absoluteerror' torna a comparacao em MAE legitima.
                Disponivel a partir do xgboost 2.0.
            eval_metric: metrica do early stopping. Se None, usa 'mae' para
                objetivo L1 e 'rmse' para L2 -- casando parada com objetivo.
            random_state: Random seed
        """
        if eval_metric is None:
            eval_metric = 'mae' if objective == 'reg:absoluteerror' else 'rmse'
        
        self.objective = objective
        self.eval_metric = eval_metric
        
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            tree_method='hist',  # Faster histogram-based
            objective=objective,
            eval_metric=eval_metric,
            random_state=random_state,
            n_jobs=-1,
            # xgboost >= 2.0: early stopping e configurado no construtor.
            early_stopping_rounds=early_stopping_rounds,
        )
        
        self.early_stopping_rounds = early_stopping_rounds
        self.best_iteration = None
        
        # Codificador tabular compartilhado com o Random Forest. `tabular`
        # permite trocar pelo TabularEncoderPlus (atributos explicaveis, ver
        # models/tabular_plus.py).
        self.tabular = tabular if tabular is not None else TabularEncoder()
        
        self.fitted = False
    
    def _build_tabular_features(self, items: List[Dict], fit: bool = False) -> np.ndarray:
        """Monta a matriz de atributos tabulares.

        Delega para `models.tabular.TabularEncoder`, compartilhado com a outra
        familia de modelos. Antes existiam duas implementacoes paralelas deste
        metodo (uma aqui, outra no modulo irmao), que poderiam divergir sem
        aviso e quebrar a premissa de que RF e XGBoost recebem exatamente os
        mesmos atributos -- premissa sem a qual o desenho fatorial nao isola o
        efeito do algoritmo.
        """
        return self.tabular.build(items, fit=fit)
    
    def fit(self, items_train: List[Dict], X_text_train: np.ndarray,
           items_val: Optional[List[Dict]] = None, X_text_val: Optional[np.ndarray] = None,
           y_train: Optional[np.ndarray] = None):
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
        
        # Concatenate text + tabular, preservando esparsidade (XGBRegressor
        # aceita CSR; densificar 85k x 10k custaria ~6,8 GB).
        X_train = _stack_features(X_text_train, X_tabular_train)
        # `y_train` pode ser passado pronto para treinar sobre o alvo
        # WINSORIZADO (ver src/models/metrics.winsorize_target). O alvo de
        # validacao permanece SEMPRE o original, para que o early stopping seja
        # avaliado contra o preco de verdade.
        if y_train is None:
            y_train = np.array([item['log_preco_normalizado'] for item in items_train])
        else:
            y_train = np.asarray(y_train, dtype=float)
        
        print(f"Feature matrix shape: {X_train.shape}")
        print(f"  Text features: {0 if X_text_train is None else X_text_train.shape[1]}")
        print(f"  Tabular features: {X_tabular_train.shape[1]}")
        
        # Prepare eval set for early stopping
        eval_set = []
        if items_val is not None:
            X_tabular_val = self._build_tabular_features(items_val, fit=False)
            
            X_val = _stack_features(X_text_val, X_tabular_val)
            y_val = np.array([item['log_preco_normalizado'] for item in items_val])
            
            eval_set = [(X_val, y_val)]
            print(f"Validation set: {X_val.shape}")
        
        print()
        
        # Train with early stopping
        # A partir do xgboost 2.0, `early_stopping_rounds` NAO e mais aceito
        # em `fit()` -- passou a ser parametro do construtor (ver
        # _build_model). Passa-lo aqui levanta TypeError.
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set if eval_set else None,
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
        
        X = _stack_features(X_text, X_tabular)
        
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
        # Os nomes tabulares vem de models.tabular.FEATURE_NAMES, para nao
        # dessincronizar da matriz efetivamente construida (a lista estava
        # hardcoded com 4 nomes quando a matriz passou a ter 5 colunas, o que
        # rotularia as importancias com o atributo errado).
        feature_names = list(text_feature_names) + list(TABULAR_FEATURE_NAMES)
        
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
                # `tabular` carrega os tres LabelEncoders ajustados (ver
                # comentario equivalente no Random Forest).
                'tabular': self.tabular,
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
        instance.tabular = data['tabular']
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
