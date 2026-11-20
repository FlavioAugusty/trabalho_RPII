"""
Atributos tabulares EXPLICAVEIS, para substituir parte do papel dos n-gramas.

Motivacao
---------
No modelo original (models/tabular.py) os unicos atributos com significado
eram quantidade, classe, familia (PDM), orgao e mes. Todo o resto da
informacao sobre o produto chegava ao modelo pelos 10 mil n-gramas de
caractere do TF-IDF -- e por isso a decomposicao SHAP de um alerta era
dominada por pedacos de texto ("ngram[ mapa]") sem leitura administrativa.

Este modulo acrescenta atributos que um auditor entende, todos disponiveis
ANTES do resultado da compra (nada que vaze o preco pago):

  Referencia de preco (calculada so no treino, fora da dobra)
    preco_tipico_item      mediana do log-preco do mesmo item de catalogo
                           (codItemCatalogo), encolhida para a da familia
                           quando ha poucas compras do item
    preco_tipico_familia   mediana do log-preco da familia (PDM)
    compras_do_item        log do numero de compras do item no treino

  Embalagem e unidade
    fator_embalagem        log do multiplicador da embalagem ("Caixa 50 UN")
    unidade                unidade canonica (unidade, folha, metro...)

  Especificacao tecnica, lida do template CATMAT ("CHAVE: VALOR")
    attr_<chave>           uma coluna por chave frequente: numerica quando o
                           valor e uma medida (mm, g, ml), categorica senao
    n_atributos            quantos atributos a especificacao traz

  Contexto da compra
    uf                     UF da unidade compradora (cadastro de UASG)
    exclusiva_me_epp       participacao exclusiva para ME/EPP
    criterio_julgamento    menor preco, maior desconto...
    categoria_item         categoria PNCP do item
    em_lote                item comprado dentro de um lote/grupo
    margem_preferencia     houve margem de preferencia

Ficam de fora, de proposito: o preco ESTIMADO (e justamente o que se quer
auditar, e funciona como teto do preco pago) e o FORNECEDOR vencedor (so e
conhecido depois da compra). Usa-los vazaria a resposta.

Vazamento no alvo
-----------------
`preco_tipico_*` sao codificacoes pelo alvo. No TREINO elas sao calculadas
fora da dobra (GroupKFold por contratacao: itens da mesma licitacao nunca
estao na dobra que calcula a propria referencia); em validacao e teste usam
as estatisticas do treino inteiro. Sem isso o modelo veria o proprio preco.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
from sklearn.model_selection import GroupKFold

from models.tabular import TabularEncoder, FEATURE_NAMES as BASE_NAMES
from preprocessing.catmat_template import valor_numerico

N_DOBRAS = 5
SUAVIZACAO = 5            # compras "virtuais" da familia no encolhimento
MIN_FREQ_CHAVE = 0.01     # chave CATMAT presente em >= 1% do treino
MAX_CHAVES = 30
MIN_FREQ_VALOR = 20       # valor categorico raro vira 'outro'
FRACAO_NUMERICA = 0.8     # chave e numerica se >= 80% dos valores sao medidas

AUSENTE = float('nan')
BINARIOS = {'exclusiva_me_epp', 'em_lote', 'margem_preferencia'}

# Chaves de texto livre: viram quase sempre 'outro' e nao explicam nada.
CHAVES_IGNORADAS = {'caracteristicas_adicionais', 'caracteristicas_adicionais_1',
                    'informacoes_adicionais', 'observacao', 'observacoes'}


def _y(items):
    return np.array([i['log_preco_normalizado'] for i in items], dtype=float)


def _mediana_por(chaves, y):
    grupos = defaultdict(list)
    for k, v in zip(chaves, y):
        grupos[k].append(v)
    return {k: (float(np.median(v)), len(v)) for k, v in grupos.items()}


class TabularEncoderPlus(TabularEncoder):
    """TabularEncoder + atributos explicaveis (ver docstring do modulo)."""

    def __init__(self, usar_preco_tipico: bool = True):
        super().__init__()
        self.usar_preco_tipico = usar_preco_tipico
        self.stats_item: Dict[str, tuple] = {}
        self.stats_familia: Dict[str, tuple] = {}
        self.mediana_global = 0.0
        self.chaves: List[str] = []
        self.chave_numerica: Dict[str, bool] = {}
        self.vocab: Dict[str, Dict[str, int]] = {}   # coluna -> valor -> codigo
        self.feature_names: List[str] = []

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _item(it):
        return it.get('catmat_codigo_item_catalogo') or 'UNKNOWN'

    @staticmethod
    def _familia(it):
        return it.get('catmat_codigo_pdm') or 'UNKNOWN'

    def _referencia(self, item_id, familia, st_item, st_fam, med_global):
        med_f, n_f = st_fam.get(familia, (med_global, 0))
        if n_f == 0:
            med_f = med_global
        med_i, n_i = st_item.get(item_id, (med_f, 0))
        ref_item = (n_i * med_i + SUAVIZACAO * med_f) / (n_i + SUAVIZACAO)
        return ref_item, med_f

    def _ajustar_vocab(self, nome, valores):
        cont = Counter(v for v in valores if v)
        vocab = {'outro': 1}
        for v, n in cont.most_common():
            if n >= MIN_FREQ_VALOR:
                vocab[v] = len(vocab) + 1
        self.vocab[nome] = vocab

    def _codificar(self, nome, valor):
        if not valor:
            return AUSENTE
        vocab = self.vocab.get(nome, {})
        return float(vocab.get(valor, vocab.get('outro', 1)))

    def descrever(self, nome: str, valor: float) -> str:
        """Valor legivel de um atributo, para a explicacao do alerta."""
        ausente = valor is None or (isinstance(valor, float) and math.isnan(valor))
        if nome in BINARIOS:
            # Em matriz esparsa o zero nao e armazenado e chega como ausente.
            return 'sim' if (not ausente and valor >= 0.5) else 'nao'
        if ausente:
            return 'ausente'
        if nome in self.vocab:
            inv = {c: v for v, c in self.vocab[nome].items()}
            return inv.get(int(round(valor)), '?')
        if nome.startswith('preco_tipico'):
            return f'R$ {math.expm1(valor):,.2f}'
        if nome in ('log_quantidade', 'fator_embalagem', 'compras_do_item'):
            return f'{math.expm1(valor):,.0f}'
        return f'{valor:g}'

    # ---------------------------------------------------------------- API

    def build(self, items: List[Dict], fit: bool = False) -> np.ndarray:
        base = super().build(items, fit=fit)
        n = len(items)
        cols, nomes = [], []

        # ---------------- referencia de preco (codificacao pelo alvo)
        if self.usar_preco_tipico:
            ids = [self._item(it) for it in items]
            fams = [self._familia(it) for it in items]
            ref_item = np.empty(n)
            ref_fam = np.empty(n)
            if fit:
                y = _y(items)
                self.mediana_global = float(np.median(y))
                self.stats_item = _mediana_por(ids, y)
                self.stats_familia = _mediana_por(fams, y)
                grupos = [it.get('numero_contratacao') or it['id'] for it in items]
                for tr, ho in GroupKFold(n_splits=N_DOBRAS).split(np.zeros(n), groups=grupos):
                    st_i = _mediana_por([ids[k] for k in tr], y[tr])
                    st_f = _mediana_por([fams[k] for k in tr], y[tr])
                    mg = float(np.median(y[tr]))
                    for k in ho:
                        ref_item[k], ref_fam[k] = self._referencia(
                            ids[k], fams[k], st_i, st_f, mg)
            else:
                for k in range(n):
                    ref_item[k], ref_fam[k] = self._referencia(
                        ids[k], fams[k], self.stats_item, self.stats_familia,
                        self.mediana_global)
            n_compras = np.array([np.log1p(self.stats_item.get(i, (0, 0))[1]) for i in ids])
            cols += [ref_item, ref_fam, n_compras]
            nomes += ['preco_tipico_item', 'preco_tipico_familia', 'compras_do_item']

        # ---------------- embalagem e unidade
        fator = np.array([np.log1p(float(it.get('fator_conversao') or 1.0)) for it in items])
        unidades = [(it.get('unidade_normalizada') or '').lower() for it in items]
        if fit:
            self._ajustar_vocab('unidade', unidades)
        cols += [fator, np.array([self._codificar('unidade', u) for u in unidades])]
        nomes += ['fator_embalagem', 'unidade']

        # ---------------- especificacao CATMAT
        attrs = [it.get('atributos_catmat') or {} for it in items]
        if fit:
            cont = Counter(k for a in attrs for k in a if k not in CHAVES_IGNORADAS)
            minimo = max(1, int(MIN_FREQ_CHAVE * n))
            self.chaves = [k for k, c in cont.most_common(MAX_CHAVES) if c >= minimo]
            for k in self.chaves:
                vals = [a[k] for a in attrs if k in a]
                nums = [valor_numerico(v) for v in vals]
                frac = sum(x is not None for x in nums) / max(1, len(vals))
                self.chave_numerica[k] = frac >= FRACAO_NUMERICA
                if not self.chave_numerica[k]:
                    self._ajustar_vocab(f'attr_{k}', vals)
        for k in self.chaves:
            col = np.full(n, AUSENTE)
            for j, a in enumerate(attrs):
                v = a.get(k)
                if v is None:
                    continue
                if self.chave_numerica[k]:
                    num = valor_numerico(v)
                    col[j] = num[0] if num else AUSENTE
                else:
                    col[j] = self._codificar(f'attr_{k}', v)
            cols.append(col)
            nomes.append(f'attr_{k}')
        cols.append(np.array([float(len(a)) for a in attrs]))
        nomes.append('n_atributos')

        # ---------------- contexto da compra
        ufs = [it.get('uf') or '' for it in items]
        criterios = [(it.get('criterio_julgamento') or '').lower() for it in items]
        categorias = [(it.get('item_categoria') or '').lower() for it in items]
        if fit:
            self._ajustar_vocab('uf', ufs)
            self._ajustar_vocab('criterio_julgamento', criterios)
            self._ajustar_vocab('categoria_item', categorias)
        cols += [
            np.array([self._codificar('uf', u) for u in ufs]),
            np.array([1.0 if 'exclusiva' in (it.get('tipo_beneficio') or '').lower()
                      else 0.0 for it in items]),
            np.array([self._codificar('criterio_julgamento', c) for c in criterios]),
            np.array([self._codificar('categoria_item', c) for c in categorias]),
            np.array([1.0 if (it.get('numero_grupo') or 0) not in (0, '0', None)
                      else 0.0 for it in items]),
            np.array([1.0 if it.get('margem_preferencia') else 0.0 for it in items]),
        ]
        nomes += ['uf', 'exclusiva_me_epp', 'criterio_julgamento',
                  'categoria_item', 'em_lote', 'margem_preferencia']

        self.feature_names = list(BASE_NAMES) + nomes
        return np.column_stack([base] + cols)
