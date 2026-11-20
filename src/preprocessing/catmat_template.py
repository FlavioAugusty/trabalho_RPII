"""
Leitura dos atributos estruturados do template CATMAT.

A descricao detalhada do Compras.gov.br segue o Padrao Descritivo de Material
(PDM) do catalogo: o nome do PDM, seguido de pares "CHAVE: VALOR" separados por
virgula. Exemplo real (API, 03/2026):

    "CLIPE, TRATAMENTO SUPERFICIAL: NIQUELADO , TAMANHO: 4/0 ,
     MATERIAL: ACO CARBONO , FORMATO: PARALELO"

Em vez de procurar atributos com expressoes regulares soltas sobre o texto
livre (o que faz `entities.py`), este modulo le diretamente os pares do
template. Cada chave vira um atributo com nome proprio ("material",
"comprimento"), o que permite que o SHAP explique a predicao com termos que
um auditor entende -- "material = aco carbono elevou o preco" -- em vez de
n-gramas de caractere.

Os valores numericos com unidade de medida ("30 CM", "75 G/M2", "500 ML") sao
convertidos para uma unidade canonica por dimensao (mm, g, ml), para que
"30 CM" e "300 MM" sejam o mesmo numero.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

# Fatores para a unidade canonica de cada dimensao.
_UNIDADES = {
    # comprimento -> mm
    'mm': ('mm', 1.0), 'cm': ('mm', 10.0), 'm': ('mm', 1000.0),
    'mt': ('mm', 1000.0), 'metro': ('mm', 1000.0), 'metros': ('mm', 1000.0),
    'pol': ('mm', 25.4), 'polegada': ('mm', 25.4), 'polegadas': ('mm', 25.4),
    # massa / gramatura -> g (g/m2 e tratado como g)
    'g': ('g', 1.0), 'gr': ('g', 1.0), 'gramas': ('g', 1.0), 'g/m2': ('g', 1.0),
    'g/m²': ('g', 1.0), 'kg': ('g', 1000.0), 'mg': ('g', 0.001),
    # volume -> ml
    'ml': ('ml', 1.0), 'l': ('ml', 1000.0), 'lt': ('ml', 1000.0),
    'litro': ('ml', 1000.0), 'litros': ('ml', 1000.0),
    # contagens (sem dimensao)
    'un': ('', 1.0), 'und': ('', 1.0), 'unidade': ('', 1.0),
    'unidades': ('', 1.0), 'fl': ('', 1.0), 'fls': ('', 1.0),
    'folha': ('', 1.0), 'folhas': ('', 1.0),
}

_NUM_UNIDADE = re.compile(
    r'^\s*(\d+(?:[.,]\d+)?)\s*(' + '|'.join(
        sorted((re.escape(u) for u in _UNIDADES), key=len, reverse=True)) +
    r')?\b\.?\s*$', re.IGNORECASE)

_SO_NUMERO = re.compile(r'^\s*(\d+(?:[.,]\d+)?)\s*$')

# Separa "CHAVE: VALOR". A chave e curta (ate ~40 caracteres), sem digitos
# no inicio, para nao confundir com horarios ou proporcoes ("1:2").
_PAR = re.compile(r'^\s*([^:\d][^:]{0,40}?)\s*:\s*(.+?)\s*$')


def _sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize('NFD', texto)
    return ''.join(c for c in decomposto if not unicodedata.combining(c))


def normalizar_chave(chave: str) -> str:
    """'MATERIAL CABEÇA' -> 'material_cabeca'."""
    chave = _sem_acento(chave).lower()
    chave = re.sub(r'[^a-z0-9]+', '_', chave).strip('_')
    return chave


def normalizar_valor(valor: str) -> str:
    """Minusculas, sem acento e com espacos colapsados."""
    valor = _sem_acento(valor).lower()
    valor = re.sub(r'\s+', ' ', valor).strip(' .;')
    return valor


def valor_numerico(valor: str) -> Optional[Tuple[float, str]]:
    """Converte '30 cm' em (300.0, 'mm'); '120' em (120.0, ''); senao None."""
    m = _NUM_UNIDADE.match(valor)
    if not m:
        return None
    numero = float(m.group(1).replace(',', '.'))
    unidade = (m.group(2) or '').lower()
    if unidade:
        canonica, fator = _UNIDADES[unidade]
        return numero * fator, canonica
    return numero, ''


def _compacto(texto: str) -> Tuple[str, List[int]]:
    """Texto normalizado so com [a-z0-9] e o mapa posicao -> posicao original."""
    norm = _sem_acento(texto).lower()
    chars, pos = [], []
    for i, ch in enumerate(norm):
        if ch.isalnum():
            chars.append(ch)
            pos.append(i)
    return ''.join(chars), pos


def coletar_chaves(descricoes: Iterable[str], min_freq: int = 10) -> List[str]:
    """Vocabulario de chaves do template, aprendido das descricoes com ':'.

    Usado para ler as descricoes que trazem os mesmos pares SEM os dois-pontos
    ("MATERIAL PLASTICO, COR AZUL"), que sao a maioria no Compras.gov.br.
    """
    cont: Counter = Counter()
    for d in descricoes:
        cont.update(parse_template(d).keys())
    return [k for k, n in cont.items() if n >= min_freq]


def parse_template(descricao: str, chaves: Optional[List[str]] = None) -> Dict[str, str]:
    """Extrai os pares CHAVE: VALOR de uma descricao no padrao CATMAT.

    O primeiro segmento e o nome do PDM e e descartado -- a familia ja e um
    atributo do modelo. Segmentos sem chave sao continuacao do valor anterior
    (valores podem conter virgulas, como "1a via branca, 2a via amarela").

    Args:
        descricao: texto da descricao.
        chaves: vocabulario de chaves conhecidas (ver `coletar_chaves`). Se
            informado, segmentos SEM ':' tambem sao lidos, procurando a chave
            conhecida mais longa no inicio do segmento -- inclusive quando a
            exportacao colou as palavras ("MATERIALPONTA LATAO").

    Returns:
        dicionario {chave_normalizada: valor_normalizado}. Vazio quando a
        descricao nao segue o template.
    """
    if not descricao:
        return {}
    atributos: Dict[str, str] = {}
    ultima: Optional[str] = None
    compactas = None
    if chaves:
        compactas = sorted(((k.replace('_', ''), k) for k in chaves),
                           key=lambda t: len(t[0]), reverse=True)
    # Virgula decimal ("108,5 CM") nao separa atributos.
    texto = re.sub(r'(\d),(\d)', r'\1.\2', str(descricao))
    for n_seg, segmento in enumerate(texto.split(',')):
        m = _PAR.match(segmento)
        if m:
            chave = normalizar_chave(m.group(1))
            valor = normalizar_valor(m.group(2))
            if chave and valor:
                atributos[chave] = valor
                ultima = chave
            continue
        if compactas and n_seg > 0:
            comp, pos = _compacto(segmento)
            achou = False
            for kc, k in compactas:
                if kc and comp.startswith(kc) and len(comp) > len(kc):
                    valor = normalizar_valor(
                        _sem_acento(segmento).lower()[pos[len(kc) - 1] + 1:])
                    valor = re.sub(r'^[^a-z0-9]+', '', valor)
                    if valor:
                        atributos[k] = valor
                        ultima = k
                        achou = True
                    break
            if achou:
                continue
        if ultima is not None:
            resto = normalizar_valor(segmento)
            if resto:
                atributos[ultima] = f'{atributos[ultima]}, {resto}'
    return atributos
