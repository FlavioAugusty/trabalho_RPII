"""
Baseline 2: Ridge regression over TF-IDF features.

Segunda das tres baselines previstas no plano de projeto (Secao 4.5). Serve
para separar dois ganhos que a comparacao contra a mediana por CATMAT confunde:

- o ganho de simplesmente USAR a descricao textual como preditor; e
- o ganho de usar um modelo NAO LINEAR baseado em arvores.

Se a Ridge sobre TF-IDF ja captura a maior parte do ganho, a contribuicao dos
regressores por arvore e menor do que a comparacao contra a mediana sugere. E
justamente esse o teste que o plano pede.

Alvo: log(1 + valor_unitario_normalizado), igual aos demais modelos.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from models.metrics import regression_metrics


class RidgeTFIDFBaseline:
    """Ridge sobre a matriz TF-IDF, com atributos tabulares minimos."""

    def __init__(self, alpha: float = 1.0, use_tabular: bool = True,
                 random_state: int = 42):
        """
        Args:
            alpha: forca da regularizacao L2
            use_tabular: se True, concatena log(quantidade) a matriz textual
            random_state: semente (Ridge e deterministico; mantido por simetria)
        """
        self.alpha = alpha
        self.use_tabular = use_tabular
        self.random_state = random_state
        self.model = Ridge(alpha=alpha, random_state=random_state)
        self.scaler = StandardScaler()
        self.fitted = False

    # -- atributos tabulares -------------------------------------------------

    def _build_tabular(self, items: List[Dict], fit: bool = False) -> Optional[np.ndarray]:
        """Monta atributos tabulares numericos.

        Mantido deliberadamente enxuto: a baseline existe para medir o poder da
        representacao TEXTUAL, nao para competir em engenharia de atributos.
        Usa log1p da quantidade, que captura ganho de escala.
        """
        if not self.use_tabular:
            return None

        qty = np.array([
            float(item.get('quantidade_contratada') or 0.0) for item in items
        ], dtype=float).reshape(-1, 1)
        qty = np.log1p(np.clip(qty, 0, None))

        if fit:
            return self.scaler.fit_transform(qty)
        return self.scaler.transform(qty)

    def _stack(self, X_text, items: List[Dict], fit: bool = False):
        """Concatena matriz textual (esparsa ou densa) com os tabulares."""
        X_tab = self._build_tabular(items, fit=fit)
        if X_tab is None:
            return X_text

        if sparse.issparse(X_text):
            # hstack esparso evita densificar 10.000 colunas por item
            return sparse.hstack([X_text, sparse.csr_matrix(X_tab)], format='csr')
        return np.hstack([X_text, X_tab])

    # -- API -----------------------------------------------------------------

    def fit(self, items: List[Dict], X_text, y: Optional[np.ndarray] = None):
        """Treina a Ridge.

        Args:
            items: dicionarios de atributos (treino)
            X_text: matriz textual do treino
            y: alvo opcional. Passar explicitamente permite treinar sobre o
               alvo WINSORIZADO sem alterar os itens.
        """
        if y is None:
            y = np.array([item['log_preco_normalizado'] for item in items], dtype=float)

        X = self._stack(X_text, items, fit=True)
        print(f"Treinando Ridge (alpha={self.alpha}) sobre {X.shape}...")
        self.model.fit(X, y)
        self.fitted = True
        print("✓ Ridge treinada")

    def predict(self, items: List[Dict], X_text) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Modelo nao treinado. Chame fit() primeiro.")
        X = self._stack(X_text, items, fit=False)
        return self.model.predict(X)

    def evaluate(self, items: List[Dict], X_text,
                 partition_name: str = 'validation') -> Dict:
        y_pred = self.predict(items, X_text)
        y_true = np.array([item['log_preco_normalizado'] for item in items], dtype=float)

        metrics = regression_metrics(y_true, y_pred)
        metrics['partition'] = partition_name
        metrics['model'] = 'baseline_ridge_tfidf'

        print(f"Ridge/TF-IDF em {partition_name}: "
              f"MAE={metrics['mae_log']:.4f} RMSE={metrics['rmse_log']:.4f}")
        return metrics

    # -- persistencia --------------------------------------------------------

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'alpha': self.alpha,
                'use_tabular': self.use_tabular,
                'fitted': self.fitted,
            }, f)
        print(f"✓ Ridge salva em {path}")

    @classmethod
    def load(cls, path: str) -> 'RidgeTFIDFBaseline':
        with open(path, 'rb') as f:
            data = pickle.load(f)
        inst = cls(alpha=data['alpha'], use_tabular=data['use_tabular'])
        inst.model = data['model']
        inst.scaler = data['scaler']
        inst.fitted = data['fitted']
        return inst
