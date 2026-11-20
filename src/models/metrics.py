"""
Shared evaluation utilities: regression metrics, alert-detection metrics and
target winsorization.

Este modulo concentra tres coisas que o plano de projeto exige e que estavam
ausentes da implementacao:

1. `precisao@k` para avaliar a capacidade de deteccao de alertas (Secao 4.5).
2. Winsorizacao do alvo, uma das tres mitigacoes previstas contra a presenca
   de itens previamente superfaturados no conjunto de treino (Secao 4.4).
3. Rotulos-proxy de suspeicao ex-post, necessarios porque NAO existem rotulos
   de sobrepreco confirmado neste conjunto de dados.

AVISO METODOLOGICO SOBRE precisao@k
-----------------------------------
Sobrepreco confirmado por orgao de controle nao e observavel aqui. A
`precisao@k` calculada abaixo mede concordancia com um SINAL ROBUSTO EX-POST
dentro da familia do item -- nao com a verdade. Consequencia direta e
importante: a baseline `P75 + 1,5xIQR` compartilha a logica do rotulo-proxy e
por isso obtem precisao artificialmente alta. Ela deve ser lida como
referencia de concordancia, nunca como prova de acuracia. Qualquer leitura
dessas cifras precisa carregar essa ressalva.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse


# ---------------------------------------------------------------------------
# Montagem da matriz de atributos
# ---------------------------------------------------------------------------

def stack_features(X_text, X_tabular):
    """Concatena matriz textual e tabular PRESERVANDO esparsidade.

    A implementacao original densificava (`X_text.toarray()`) antes do
    `np.hstack`. Com a matriz TF-IDF real (63 mil itens x 10 mil n-gramas de
    caractere, 96,5% esparsa) isso aloca cerca de 5 GB em float64 sem
    necessidade. RandomForestRegressor e XGBRegressor aceitam CSR diretamente.

    Compartilhado por RF e XGBoost para que as duas matrizes sejam montadas de
    forma identica -- condicao para a comparacao entre algoritmos ser justa.
    """
    if X_text is None:  # modelo so com atributos tabulares
        return np.asarray(X_tabular, dtype=float)
    if sparse.issparse(X_text):
        return sparse.hstack([X_text, sparse.csr_matrix(X_tabular)], format='csr')
    return np.hstack([X_text, X_tabular])


# ---------------------------------------------------------------------------
# Metricas de regressao
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """MAE/RMSE em escala logaritmica + distribuicao da razao de precos.

    Mantem exatamente os mesmos nomes de chave usados por
    `RFPricePredictor.evaluate` e `XGBPricePredictor.evaluate`, para que
    modelos e baselines possam ser comparados na mesma tabela.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    residuals = y_true - y_pred
    price_ratios = np.exp(residuals)

    return {
        'n_items': int(len(y_true)),
        'mae_log': float(np.mean(np.abs(residuals))),
        'rmse_log': float(np.sqrt(np.mean(residuals ** 2))),
        'residual_mean': float(np.mean(residuals)),
        'residual_std': float(np.std(residuals)),
        'residual_median': float(np.median(residuals)),
        'price_ratio_mean': float(np.mean(price_ratios)),
        'price_ratio_median': float(np.median(price_ratios)),
        'price_ratio_std': float(np.std(price_ratios)),
        'price_ratio_p90': float(np.percentile(price_ratios, 90)),
        'price_ratio_p95': float(np.percentile(price_ratios, 95)),
        'price_ratio_p99': float(np.percentile(price_ratios, 99)),
    }


# ---------------------------------------------------------------------------
# Winsorizacao do alvo
# ---------------------------------------------------------------------------

def winsorize_target(y: np.ndarray,
                     lower_pct: float = 1.0,
                     upper_pct: float = 99.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Winsoriza o alvo, truncando caudas nos percentis informados.

    Motivacao (plano, Secao 4.4): se um item ja superfaturado entra no treino,
    o modelo aprende o sobrepreco como se fosse preco normal e deixa de
    sinalizar casos semelhantes. Truncar a cauda superior reduz a influencia
    desses pontos sem descarta-los.

    IMPORTANTE: winsorizar e operacao de TREINO. Os limites sao estimados no
    treino e o alvo de validacao/teste permanece intocado -- caso contrario a
    metrica de erro seria calculada contra um alvo adulterado.

    Args:
        y: vetor do alvo (log(1+preco))
        lower_pct: percentil inferior de corte
        upper_pct: percentil superior de corte

    Returns:
        (y_winsorizado, estatisticas)
    """
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y, {'lower_bound': float('nan'), 'upper_bound': float('nan'),
                   'n_clipped_low': 0, 'n_clipped_high': 0, 'pct_clipped': 0.0}

    lower = float(np.percentile(y, lower_pct))
    upper = float(np.percentile(y, upper_pct))

    n_low = int(np.sum(y < lower))
    n_high = int(np.sum(y > upper))

    y_w = np.clip(y, lower, upper)

    stats = {
        'lower_pct': lower_pct,
        'upper_pct': upper_pct,
        'lower_bound': lower,
        'upper_bound': upper,
        'n_clipped_low': n_low,
        'n_clipped_high': n_high,
        'pct_clipped': float(100.0 * (n_low + n_high) / len(y)),
    }
    return y_w, stats


# ---------------------------------------------------------------------------
# Rotulos-proxy de suspeicao ex-post
# ---------------------------------------------------------------------------

def family_key(item: Dict) -> str:
    """Chave de familia do item.

    Usa o PDM (Padrao Descritivo de Material) combinado com a unidade
    normalizada. O PDM e o agrupamento canonico do CATMAT ("CAPA PROCESSO",
    "BLOCO RECADO") e vem preenchido no payload real; a unidade entra na chave
    porque comparar preco por FOLHA com preco por UNIDADE nao faz sentido.
    Cai para o substantivo canonico quando o PDM esta ausente.
    """
    pdm = (item.get('catmat_codigo_pdm') or '').strip()
    unid = (item.get('unidade_normalizada') or '').strip().upper()
    if pdm:
        return f'pdm:{pdm}|{unid}'
    subst = (item.get('substantivo_canonico') or 'desconhecido').strip().lower()
    return f'subst:{subst}|{unid}'


def build_expost_proxy_labels(items: List[Dict],
                              min_family_size: int = 5,
                              iqr_multiplier: float = 1.5) -> np.ndarray:
    """Marca itens como suspeitos por desvio robusto DENTRO da familia.

    Regra: suspeito se preco > P75 + k x IQR da sua familia.

    Este e um rotulo EX-POST e APROXIMADO: ele usa a distribuicao observada do
    proprio conjunto avaliado (informacao indisponivel no momento da predicao)
    e nao representa irregularidade confirmada. Serve apenas para dar uma
    referencia comum de concordancia entre modelos.

    Familias com menos de `min_family_size` itens nao recebem rotulo positivo,
    porque quartis sobre 2 ou 3 observacoes nao sao informativos.

    Returns:
        Vetor booleano alinhado a `items`.
    """
    groups: Dict[str, List[int]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(family_key(item), []).append(idx)

    labels = np.zeros(len(items), dtype=bool)

    for _, idxs in groups.items():
        if len(idxs) < min_family_size:
            continue
        prices = np.array([items[i].get('valor_unitario_normalizado') or 0.0
                           for i in idxs], dtype=float)
        valid = prices > 0
        if valid.sum() < min_family_size:
            continue
        p25, p75 = np.percentile(prices[valid], [25, 75])
        iqr = p75 - p25
        threshold = p75 + iqr_multiplier * iqr
        for i in idxs:
            price = items[i].get('valor_unitario_normalizado') or 0.0
            if price > 0 and price > threshold:
                labels[i] = True

    return labels


# ---------------------------------------------------------------------------
# precisao@k
# ---------------------------------------------------------------------------

def precision_at_k(scores: np.ndarray,
                   labels: np.ndarray,
                   k_values: Sequence[int] = (10, 20, 50, 100)) -> Dict[str, Optional[float]]:
    """Precisao@k: fracao de positivos entre os k itens de maior score.

    Args:
        scores: score de suspeicao por item (aqui, a razao R_i = obs/predito)
        labels: rotulos booleanos (proxy ex-post)
        k_values: valores de k a avaliar

    Returns:
        {'p_at_10': 0.4, ...}. O valor e None quando k > n de itens, para nao
        inventar precisao sobre uma lista mais curta que k.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)

    order = np.argsort(-scores)  # decrescente
    out: Dict[str, Optional[float]] = {}

    for k in k_values:
        if k > len(scores):
            out[f'p_at_{k}'] = None
            continue
        topk = order[:k]
        out[f'p_at_{k}'] = float(labels[topk].sum() / k)

    out['n_positivos_proxy'] = int(labels.sum())
    out['taxa_base_proxy'] = float(labels.mean()) if len(labels) else 0.0
    return out


def alert_detection_metrics(items: List[Dict],
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            k_values: Sequence[int] = (10, 20, 50, 100),
                            proxy_labels: Optional[np.ndarray] = None) -> Dict:
    """Consolida as metricas de deteccao de alertas de um modelo.

    `proxy_labels` pode ser passado pronto para garantir que TODOS os modelos
    sejam avaliados contra exatamente o mesmo rotulo -- se cada um recalcular o
    proxy, a comparacao deixa de ser justa.
    """
    if proxy_labels is None:
        proxy_labels = build_expost_proxy_labels(items)

    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    price_ratios = np.exp(residuals)

    metrics = precision_at_k(price_ratios, proxy_labels, k_values)
    metrics['lift_at_10'] = (
        metrics['p_at_10'] / metrics['taxa_base_proxy']
        if metrics.get('p_at_10') and metrics['taxa_base_proxy'] > 0 else None
    )
    return metrics
