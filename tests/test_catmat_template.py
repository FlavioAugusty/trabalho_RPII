import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.catmat_template import parse_template, valor_numerico


def test_pares_chave_valor():
    d = ('CLIPE, TRATAMENTO SUPERFICIAL: NIQUELADO , TAMANHO: 4/0 , '
         'MATERIAL: AÇO CARBONO , FORMATO: PARALELO ')
    assert parse_template(d) == {
        'tratamento_superficial': 'niquelado', 'tamanho': '4/0',
        'material': 'aco carbono', 'formato': 'paralelo'}


def test_virgula_decimal_nao_separa():
    a = parse_template('PASTA ARQUIVO, LARGURA: 108,5 CM, ALTURA: 68 CM')
    assert a['largura'] == '108.5 cm'
    assert valor_numerico(a['largura']) == (1085.0, 'mm')
    assert valor_numerico(a['altura']) == (680.0, 'mm')


def test_valor_com_virgula_continua():
    a = parse_template('IMPRESSO, COR: 1A VIA BRANCA, 2A VIA AMARELA, TIPO: BLOCO')
    assert a['cor'] == '1a via branca, 2a via amarela'
    assert a['tipo'] == 'bloco'


def test_texto_livre_vazio():
    assert parse_template('PAPEL A4 BRANCO 75G RESMA 500 FOLHAS') == {}
    assert parse_template('') == {}


def test_unidades():
    assert valor_numerico('75 g/m2') == (75.0, 'g')
    assert valor_numerico('1 l') == (1000.0, 'ml')
    assert valor_numerico('120') == (120.0, '')
    assert valor_numerico('aco') is None
