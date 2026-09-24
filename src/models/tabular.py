"""
Construcao dos atributos tabulares, compartilhada por Random Forest e XGBoost.

Por que um modulo separado
--------------------------
`train_random_forest.py` e `train_xgboost.py` mantinham DUAS copias do mesmo
`_build_tabular_features`, com o comentario "identical to RF". Duas copias
podem divergir sem aviso -- e, se divergirem, a comparacao entre algoritmos
deixa de isolar o efeito do algoritmo, que e todo o ponto do desenho fatorial.
Centralizar aqui garante que as duas familias de modelo recebam exatamente a
mesma matriz tabular.

Atributos produzidos (plano de projeto, Tabela 1)
------------------------------------------------
    log_quantidade   log(1 + quantidade_contratada) -- ganho de escala
    catmat_classe    codigo de classe CATMAT (codificado)
    catmat_pdm       codigo do PDM (codificado) -- a FAMILIA do item
    orgao            CNPJ base do orgao, 8 primeiros digitos (codificado)
    mes_ordinal      meses decorridos desde 2025-05 -- tendencia temporal

Nota sobre `catmat_pdm`
----------------------
A versao inicial nao incluia o PDM. No escopo deste trabalho (grupo 75), a
classe CATMAT assume apenas 4 valores (7510/7520/7530/7540) e por isso quase
nao discrimina. O PDM ("CAPA PROCESSO", "BLOCO RECADO") tem milhares de valores
e e o categorico de maior poder preditivo disponivel. Sem ele os regressores
disputavam em desvantagem estrutural contra a baseline por familia -- que usa
exatamente essa chave -- e a comparacao media o atributo ausente, nao o modelo.

Nota sobre a codificacao
------------------------
Usamos LabelEncoder (codificacao ordinal). Para modelos baseados em arvore isso
e aceitavel, pois a arvore pode isolar qualquer valor com cortes sucessivos,
embora exija mais profundidade do que uma codificacao one-hot ou por alvo.
Categorias nao vistas no treino recebem -1, valor que nao colide com nenhum
codigo valido.
"""

from typing import Dict, List

import numpy as np
from sklearn.preprocessing import LabelEncoder

# Mes de referencia do inicio da janela temporal do estudo.
BASE_YEAR, BASE_MONTH = 2025, 5

FEATURE_NAMES = ['log_quantidade', 'catmat_classe', 'catmat_pdm',
                 'orgao', 'mes_ordinal']


class TabularEncoder:
    """Codifica os atributos tabulares, mantendo os encoders ajustados."""

    def __init__(self):
        self.catmat_encoder = LabelEncoder()
        self.pdm_encoder = LabelEncoder()
        self.orgao_encoder = LabelEncoder()
        self.fitted = False

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _month_ordinal(mes: str) -> int:
        """Converte 'YYYY-MM' em meses decorridos desde a base."""
        try:
            year, month = map(int, str(mes).split('-')[:2])
        except (ValueError, AttributeError):
            return 0
        return (year - BASE_YEAR) * 12 + (month - BASE_MONTH)

    @staticmethod
    def _transform_known(encoder: LabelEncoder, values: List[str]) -> np.ndarray:
        """Aplica o encoder, mapeando categorias nao vistas para -1."""
        known = set(encoder.classes_)
        out = np.empty(len(values), dtype=float)
        # Transforma em lote apenas os valores conhecidos (transform item a item
        # em 63 mil linhas e ordens de magnitude mais lento).
        mask = np.array([v in known for v in values])
        if mask.any():
            out[mask] = encoder.transform([v for v, m in zip(values, mask) if m])
        out[~mask] = -1.0
        return out

    # -- API -----------------------------------------------------------------

    def build(self, items: List[Dict], fit: bool = False) -> np.ndarray:
        """Monta a matriz tabular densa (n_itens x 5).

        Args:
            items: dicionarios de atributos
            fit: True apenas no conjunto de TREINO. Ajustar os encoders em
                 validacao ou teste vazaria informacao entre particoes.
        """
        log_qtd = np.empty(len(items), dtype=float)
        catmat_values, pdm_values, orgao_values = [], [], []
        mes_ordinal = np.empty(len(items), dtype=float)

        for i, item in enumerate(items):
            qtd = item.get('quantidade_contratada')
            qtd = float(qtd) if qtd else 0.0
            log_qtd[i] = np.log1p(qtd) if qtd > 0 else 0.0

            catmat_values.append(str(item.get('catmat_codigo_classe') or 'UNKNOWN'))
            pdm_values.append(str(item.get('catmat_codigo_pdm') or 'UNKNOWN'))

            cnpj = item.get('orgao_cnpj') or ''
            orgao_values.append(cnpj[:8] if cnpj else 'UNKNOWN')

            mes_ordinal[i] = self._month_ordinal(item.get('mes_homologacao') or '')

        if fit:
            catmat_enc = self.catmat_encoder.fit_transform(catmat_values).astype(float)
            pdm_enc = self.pdm_encoder.fit_transform(pdm_values).astype(float)
            orgao_enc = self.orgao_encoder.fit_transform(orgao_values).astype(float)
            self.fitted = True
        else:
            if not self.fitted:
                raise ValueError(
                    "TabularEncoder nao ajustado: chame build(..., fit=True) "
                    "no conjunto de treino antes de transformar val/test.")
            catmat_enc = self._transform_known(self.catmat_encoder, catmat_values)
            pdm_enc = self._transform_known(self.pdm_encoder, pdm_values)
            orgao_enc = self._transform_known(self.orgao_encoder, orgao_values)

        return np.column_stack([log_qtd, catmat_enc, pdm_enc, orgao_enc, mes_ordinal])

    def cardinalities(self) -> Dict[str, int]:
        """Numero de categorias vistas no treino, para relato no relatorio."""
        if not self.fitted:
            return {}
        return {
            'catmat_classe': len(self.catmat_encoder.classes_),
            'catmat_pdm': len(self.pdm_encoder.classes_),
            'orgao': len(self.orgao_encoder.classes_),
        }
