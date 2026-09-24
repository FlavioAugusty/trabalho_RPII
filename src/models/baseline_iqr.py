"""
Baseline 3: regra nao parametrica P75 + 1,5 x IQR por familia.

Terceira baseline prevista no plano (Secao 4.5), e a que representa a pratica
corrente descrita por Silva et al. (2023): agrupar itens equivalentes e
sinalizar como suspeito todo preco acima de P75 + 1,5 x IQR do grupo.

Duas observacoes que o relatorio precisa carregar:

1. A regra e um DETECTOR, nao um estimador. Para entrar na mesma tabela de MAE
   e RMSE dos demais modelos, ela precisa emitir uma predicao pontual; usamos a
   mediana da familia. O limiar P75 + 1,5 x IQR continua sendo o criterio de
   alerta, avaliado separadamente.

2. Ela e NAO CONDICIONAL: compara precos dentro do grupo sem levar em conta
   quantidade, orgao, regiao ou data. Essa e exatamente a lacuna metodologica
   que o projeto se propoe a preencher, e o motivo de ela servir como
   referencia de comparacao.

ATENCAO: o rotulo-proxy de suspeicao usado na precisao@k
(`metrics.build_expost_proxy_labels`) e construido com a MESMA logica de IQR
por familia. Logo, a precisao@k desta baseline e circular por construcao e nao
deve ser lida como evidencia de acuracia superior.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from models.metrics import family_key, regression_metrics


class IQRFamilyBaseline:
    """Mediana da familia como predicao; P75 + k x IQR como limiar de alerta."""

    def __init__(self, iqr_multiplier: float = 1.5, min_family_size: int = 5):
        """
        Args:
            iqr_multiplier: multiplicador do IQR (1,5 = convencao de Tukey)
            min_family_size: minimo de itens para a familia ter estatistica
                             propria. Quartis sobre 2 ou 3 observacoes nao sao
                             informativos, entao familias menores recaem no
                             agregado global.
        """
        self.iqr_multiplier = iqr_multiplier
        self.min_family_size = min_family_size

        # {familia: {mediana_log, p75, iqr, limiar, n}}
        self.family_stats: Dict[str, Dict[str, float]] = {}
        self.global_stats: Dict[str, float] = {}
        self.fitted = False

    def fit(self, items: List[Dict], y: Optional[np.ndarray] = None):
        """Calcula estatisticas por familia no conjunto de TREINO.

        Args:
            items: itens de treino
            y: alvo opcional (log). Permite treinar sobre alvo winsorizado.
        """
        if y is None:
            y = np.array([item['log_preco_normalizado'] for item in items], dtype=float)
        y = np.asarray(y, dtype=float)

        groups: Dict[str, List[int]] = {}
        for idx, item in enumerate(items):
            groups.setdefault(family_key(item), []).append(idx)

        # Agregado global, usado como fallback
        g_p25, g_median, g_p75 = np.percentile(y, [25, 50, 75])
        g_iqr = g_p75 - g_p25
        self.global_stats = {
            'mediana_log': float(g_median),
            'p75': float(g_p75),
            'iqr': float(g_iqr),
            'limiar': float(g_p75 + self.iqr_multiplier * g_iqr),
            'n': int(len(y)),
        }

        for fam, idxs in groups.items():
            if len(idxs) < self.min_family_size:
                continue
            vals = y[idxs]
            p25, median, p75 = np.percentile(vals, [25, 50, 75])
            iqr = p75 - p25
            self.family_stats[fam] = {
                'mediana_log': float(median),
                'p75': float(p75),
                'iqr': float(iqr),
                'limiar': float(p75 + self.iqr_multiplier * iqr),
                'n': int(len(idxs)),
            }

        self.fitted = True
        coberto = sum(s['n'] for s in self.family_stats.values())
        print(f"✓ IQR/familia treinada: {len(self.family_stats):,} familias com "
              f"n>={self.min_family_size} ({100*coberto/len(y):.1f}% dos itens de treino)")

    def predict(self, items: List[Dict]) -> np.ndarray:
        """Predicao pontual = mediana (log) da familia, com fallback global."""
        if not self.fitted:
            raise ValueError("Modelo nao treinado. Chame fit() primeiro.")
        return np.array([
            self.family_stats.get(family_key(item), self.global_stats)['mediana_log']
            for item in items
        ], dtype=float)

    def alert_threshold(self, items: List[Dict]) -> np.ndarray:
        """Limiar de alerta (log) aplicavel a cada item."""
        if not self.fitted:
            raise ValueError("Modelo nao treinado. Chame fit() primeiro.")
        return np.array([
            self.family_stats.get(family_key(item), self.global_stats)['limiar']
            for item in items
        ], dtype=float)

    def flag_alerts(self, items: List[Dict]) -> np.ndarray:
        """Vetor booleano: preco observado acima de P75 + k x IQR da familia."""
        y_true = np.array([item['log_preco_normalizado'] for item in items], dtype=float)
        return y_true > self.alert_threshold(items)

    def coverage(self, items: List[Dict]) -> float:
        """Percentual de itens cuja familia tem estatistica propria."""
        if not items:
            return 0.0
        hits = sum(1 for item in items if family_key(item) in self.family_stats)
        return 100.0 * hits / len(items)

    def evaluate(self, items: List[Dict], partition_name: str = 'validation') -> Dict:
        y_pred = self.predict(items)
        y_true = np.array([item['log_preco_normalizado'] for item in items], dtype=float)

        metrics = regression_metrics(y_true, y_pred)
        metrics['partition'] = partition_name
        metrics['model'] = 'baseline_iqr_familia'
        metrics['cobertura_familia_pct'] = self.coverage(items)

        flags = self.flag_alerts(items)
        metrics['n_alertas_regra'] = int(flags.sum())
        metrics['taxa_alerta_regra'] = float(flags.mean()) if len(flags) else 0.0

        print(f"IQR/familia em {partition_name}: "
              f"MAE={metrics['mae_log']:.4f} RMSE={metrics['rmse_log']:.4f} "
              f"cobertura={metrics['cobertura_familia_pct']:.1f}% "
              f"alertas={metrics['n_alertas_regra']}")
        return metrics

    # -- persistencia --------------------------------------------------------

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'iqr_multiplier': self.iqr_multiplier,
                'min_family_size': self.min_family_size,
                'family_stats': self.family_stats,
                'global_stats': self.global_stats,
                'fitted': self.fitted,
            }, f)
        print(f"✓ Baseline IQR salva em {path}")

    @classmethod
    def load(cls, path: str) -> 'IQRFamilyBaseline':
        with open(path, 'rb') as f:
            data = pickle.load(f)
        inst = cls(iqr_multiplier=data['iqr_multiplier'],
                   min_family_size=data['min_family_size'])
        inst.family_stats = data['family_stats']
        inst.global_stats = data['global_stats']
        inst.fitted = data['fitted']
        return inst
