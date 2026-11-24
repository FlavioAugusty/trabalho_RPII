"""Figura do video: parcela da explicacao SHAP por atributo, antes e depois
dos atributos explicaveis (media do |SHAP| em 2.000 itens do teste)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[2]
NOMES = {
    'texto (n-gramas)': 'texto (n-gramas)',
    'preco_tipico_item': 'preço típico do item',
    'fator_embalagem': 'itens por embalagem',
    'log_quantidade': 'quantidade comprada',
    'preco_tipico_familia': 'preço típico da família',
    'exclusiva_me_epp': 'exclusiva ME/EPP',
    'catmat_classe': 'classe CATMAT',
    'catmat_pdm': 'família (PDM)',
    'orgao': 'órgão comprador',
    'mes_ordinal': 'mês da compra',
    'unidade': 'unidade',
}


def parcelas(arquivo, top=6):
    d = json.loads((RAIZ / 'reports' / arquivo).read_text())['media_abs_shap']
    total = sum(d.values())
    itens = sorted(d.items(), key=lambda kv: -kv[1])[:top]
    return [(NOMES.get(k, k), 100 * v / total) for k, v in itens]


def main():
    casos = [('Antes (modelo do relatório)', 'importancia_shap_xgb_tfidf_mae_atributos.json'),
             ('Depois (TF-IDF + atributos)', 'importancia_shap_xgb_tfidf_attr_mae_atributos.json')]
    fig, eixos = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, (titulo, arq) in zip(eixos, casos):
        p = parcelas(arq)[::-1]
        cores = ['#7f8c8d' if n.startswith('texto') else '#e67e22' for n, _ in p]
        ax.barh([n for n, _ in p], [v for _, v in p], color=cores)
        for i, (_, v) in enumerate(p):
            ax.text(v + 1, i, f'{v:.1f}%'.replace('.', ','), va='center', fontsize=13)
        ax.set_xlim(0, 95)
        ax.set_title(titulo, fontsize=16, fontweight='bold')
        ax.tick_params(axis='y', labelsize=13)
        ax.set_xlabel('parcela da explicação (média do |SHAP|)', fontsize=12)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        print(titulo, p[::-1])
    fig.tight_layout()
    saida = Path(__file__).resolve().parent / 'fig_parcela_shap.png'
    fig.savefig(saida, dpi=150)
    print('ok', saida)


if __name__ == '__main__':
    main()
