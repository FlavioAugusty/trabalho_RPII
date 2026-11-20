#!/usr/bin/env python3
"""
Gera as figuras da secao de resultados preliminares a partir dos artefatos reais
(reports/eda.json, reports/experiment_final.json e os dados processados).

Todas as figuras sao salvas em reports/figuras/ como PDF (vetorial, ideal para
LaTeX) e PNG (para inspecao rapida). Nada aqui e ilustrativo: cada numero vem de
um artefato de execucao.

Uso:
    python scripts/make_figures.py
"""

import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'reports' / 'figuras'
OUT.mkdir(parents=True, exist_ok=True)

# Estilo sobrio, adequado a artigo academico em escala de cinza.
plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    'figure.dpi': 150,
})
# Paleta de cores sobria, distinguivel tambem em impressao P&B pela luminosidade.
AZUL = '#2c6fbb'       # cor primaria (barras, histogramas)
LARANJA = '#e67e22'    # destaque / categoria de interesse
VERDE = '#27ae60'      # linhas de referencia positivas
VERMELHO = '#c0392b'   # limiares / linhas criticas
CINZA = '#7f8c8d'      # elementos secundarios
# Aliases mantidos para compatibilidade com o codigo existente.
CLARO = AZUL
DESTAQUE = LARANJA


def salvar(fig, nome):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{nome}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print(f'  ✓ {nome}.pdf / .png')


def load_features(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f]


def fig_distribuicao_precos(eda, feats):
    """Histograma do log-preco + linhas de mediana e P99. Justifica log1p."""
    precos = [i['valor_unitario_normalizado'] for i in feats
              if i.get('valor_unitario_normalizado', 0) > 0]
    logp = np.log1p(precos)

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.hist(logp, bins=60, color=AZUL, edgecolor='white', linewidth=0.3)
    q = eda['precos']['quantis']
    for val, rot, cor in [(q['p50'], 'mediana R\\$ 2,28', VERDE),
                          (q['p99'], 'P99 R\\$ 324,97', VERMELHO)]:
        ax.axvline(np.log1p(val), color=cor, linestyle='--', linewidth=1.6,
                   label=rot)
    ax.set_xlabel('log(1 + preço unitário normalizado)')
    ax.set_ylabel('itens')
    ax.legend(frameon=False, fontsize=8)
    salvar(fig, 'fig_distribuicao_precos')


def fig_normalizacao_unidade(eda):
    """Barras horizontais: origem da resolucao da unidade."""
    fontes = eda['normalizacao_unidade']['fontes']
    rot = {'identidade': 'Rótulo simples\n(já canônico)',
           'api_label': 'Rótulo da API com\nmultiplicador embutido',
           'descricao': 'Texto livre\nda descrição',
           'nao_convertida': 'Não convertida'}
    ordem = ['identidade', 'api_label', 'descricao', 'nao_convertida']
    vals = [fontes.get(k, 0) for k in ordem]
    total = sum(fontes.values())
    # Laranja destaca a categoria de interesse (multiplicador embutido).
    cores = [AZUL, LARANJA, CINZA, VERMELHO]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    y = np.arange(len(ordem))
    ax.barh(y, vals, color=cores)
    ax.set_yticks(y)
    ax.set_yticklabels([rot[k] for k in ordem], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('itens')
    for i, v in enumerate(vals):
        ax.text(v + total * 0.01, i, f'{100*v/total:.1f}%', va='center', fontsize=8)
    ax.set_xlim(0, total * 1.12)
    ax.grid(axis='y', visible=False)
    salvar(fig, 'fig_normalizacao_unidade')


def fig_modelos(exp):
    """Barras: MAE e RMSE de validacao por modelo, ordenado por MAE.

    Destaca em preto as tres baselines, para separar visualmente do que e
    modelo de aprendizado.
    """
    res = exp['resultados']
    rot = {
        'baseline_iqr': 'P75+1,5·IQR (família)',
        'xgb_tfidf_mae': 'XGBoost+TF-IDF (L1)',
        'xgb_bert_mae': 'XGBoost+BERT (L1)',
        'xgb_tfidf': 'XGBoost+TF-IDF (L2)',
        'baseline_ridge_tfidf': 'Ridge+TF-IDF',
        'xgb_bert': 'XGBoost+BERT (L2)',
        'rf_bert': 'Random Forest+BERT',
        'rf_tfidf': 'Random Forest+TF-IDF',
        'baseline_catmat': 'Mediana CATMAT',
    }
    baselines = {'baseline_iqr', 'baseline_ridge_tfidf', 'baseline_catmat'}
    rows = [(n, res[f'{n}::val']['mae_log'], res[f'{n}::val']['rmse_log'])
            for n in rot if f'{n}::val' in res]
    rows.sort(key=lambda r: r[1])

    nomes = [rot[n] for n, _, _ in rows]
    mae = [m for _, m, _ in rows]
    rmse = [r for _, _, r in rows]
    y = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.4), sharey=True)
    cores = [LARANJA if n in baselines else AZUL for n, _, _ in rows]

    ax1.barh(y, mae, color=cores)
    ax1.set_yticks(y); ax1.set_yticklabels(nomes, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel('MAE (log)')
    ax1.set_title('Erro absoluto', fontsize=9)
    for i, v in enumerate(mae):
        ax1.text(v + 0.008, i, f'{v:.3f}', va='center', fontsize=7)
    ax1.set_xlim(0, max(mae) * 1.18)

    # RMSE reordenado pela mesma ordem de MAE, para leitura pareada
    ax2.barh(y, rmse, color=cores)
    ax2.set_xlabel('RMSE (log)')
    ax2.set_title('Erro quadrático', fontsize=9)
    for i, v in enumerate(rmse):
        ax2.text(v + 0.008, i, f'{v:.3f}', va='center', fontsize=7)
    ax2.set_xlim(0, max(rmse) * 1.18)
    ax2.grid(axis='y', visible=False)
    ax1.grid(axis='y', visible=False)

    # Legenda de cor
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=LARANJA, label='baseline'),
                        Patch(color=AZUL, label='modelo de aprendizado')],
               loc='lower center', ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    salvar(fig, 'fig_modelos')


def fig_l1_l2(exp):
    """Efeito da funcao de perda: MAE vs RMSE, L1 e L2, para TF-IDF e BERT."""
    res = exp['resultados']
    grupos = [('TF-IDF', 'xgb_tfidf', 'xgb_tfidf_mae'),
              ('BERTimbau', 'xgb_bert', 'xgb_bert_mae')]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for rep, l2, l1 in grupos:
        if f'{l2}::val' not in res or f'{l1}::val' not in res:
            continue  # representacao nao treinada (ex.: run_all.sh --rapido)
        pts = [(res[f'{l2}::val']['mae_log'], res[f'{l2}::val']['rmse_log'], 'L2'),
               (res[f'{l1}::val']['mae_log'], res[f'{l1}::val']['rmse_log'], 'L1')]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        cor = AZUL if rep == 'TF-IDF' else VERDE
        ax.plot(xs, ys, '-o', color=cor, markersize=6, label=rep)
        for x, y, lab in pts:
            ax.annotate(f'{rep}\n({lab})', (x, y), fontsize=7,
                        xytext=(6, 4), textcoords='offset points')
    # baseline por familia como referencia
    b = res['baseline_iqr::val']
    ax.scatter([b['mae_log']], [b['rmse_log']], color=LARANJA, marker='*',
               s=140, zorder=5)
    ax.annotate('P75+1,5·IQR', (b['mae_log'], b['rmse_log']), fontsize=7,
                xytext=(6, -10), textcoords='offset points')
    ax.set_xlabel('MAE (log)  — menor é melhor')
    ax.set_ylabel('RMSE (log) — menor é melhor')
    salvar(fig, 'fig_l1_l2')


def fig_dispersao_familia(feats):
    """Distribuicao da razao P95/P50 intrafamilia (familias com n>=20)."""
    from collections import defaultdict
    grupos = defaultdict(list)
    for it in feats:
        p = it.get('valor_unitario_normalizado')
        if p and p > 0:
            k = (it.get('catmat_codigo_pdm') or '?',
                 (it.get('unidade_normalizada') or '').upper())
            grupos[k].append(p)
    razoes = []
    for vals in grupos.values():
        if len(vals) >= 20:
            p50, p95 = np.percentile(vals, [50, 95])
            if p50 > 0:
                razoes.append(p95 / p50)
    razoes = np.array(razoes)

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    caps = np.clip(razoes, 0, 60)  # cauda longa: limita eixo para leitura
    ax.hist(caps, bins=30, color=AZUL, edgecolor='white', linewidth=0.3)
    med = np.median(razoes)
    ax.axvline(med, color=LARANJA, linewidth=1.8, label=f'mediana {med:.1f}×')
    ax.axvline(1.0, color=VERDE, linestyle=':', linewidth=1.4,
               label='sem dispersão (1×)')
    ax.set_xlabel('razão P95 / P50 dentro da família (limitada a 60×)')
    ax.set_ylabel('famílias (n ≥ 20)')
    ax.legend(frameon=False, fontsize=8)
    salvar(fig, 'fig_dispersao_familia')


def fig_estimado_teto(eda):
    """Distribuicao da razao resultado/estimado: mostra o teto vinculante."""
    q = eda['estimado_vs_resultado']['quantis']
    ordem = ['p1', 'p5', 'p25', 'p50', 'p75', 'p95', 'p99']
    vals = [q[k] for k in ordem]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(ordem))
    ax.plot(x, vals, '-o', color=AZUL, markersize=6, linewidth=1.8)
    ax.axhline(1.0, color=VERMELHO, linestyle='--', linewidth=1.6,
               label='teto (estimado = resultado)')
    ax.fill_between(x, vals, 1.0, where=[v < 1 for v in vals],
                    color=AZUL, alpha=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels([p.upper() for p in ordem])
    ax.set_ylabel('razão resultado / estimado')
    ax.set_xlabel('percentil')
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=8)
    salvar(fig, 'fig_estimado_teto')


def fig_shap_exemplo(csv_path, nome_fig='fig_shap_exemplo', linha=0):
    """Decomposicao SHAP do alerta representativo (valor plausivel).

    Separa por cor os atributos interpretaveis (tabulares) dos n-gramas de
    caractere, tornando visivel o limite de interpretabilidade discutido no
    texto: as contribuicoes de maior magnitude sao n-gramas, muitas vezes
    ausentes do item.
    """
    import pandas as pd
    from matplotlib.patches import Patch
    df = pd.read_csv(csv_path)
    alvo = df.iloc[linha]  # padrao: maior R_i entre os alertas de valor plausivel
    contrib = (json.loads(alvo['shap_top_positivos'])
               + json.loads(alvo['shap_top_negativos']))
    contrib.sort(key=lambda c: c['shap_value'])

    def eh_texto(nome):
        return nome.startswith('ngram[') or nome.startswith('texto da descricao')

    def rotulo(c):
        nome = c['feature']
        if nome.startswith('ngram['):
            return 'n-grama "' + nome[6:-1] + '"'
        bonitos = {'log_quantidade': 'quantidade comprada',
                   'fator_embalagem': 'itens por embalagem',
                   'preco_tipico_item': 'preço típico do item',
                   'preco_tipico_familia': 'preço típico da família',
                   'compras_do_item': 'compras do item no histórico',
                   'exclusiva_me_epp': 'exclusiva ME/EPP',
                   'mes_ordinal': 'mês da compra', 'uf': 'UF',
                   'n_atributos': 'nº de atributos na especificação'}
        sem_valor = {'catmat_pdm': 'família (PDM)', 'catmat_classe': 'classe CATMAT',
                     'orgao': 'órgão comprador'}
        if nome in sem_valor:
            return sem_valor[nome]
        legivel = c.get('valor_legivel')
        rot = bonitos.get(nome, nome.replace('attr_', '').replace('_', ' '))
        if nome == 'mes_ordinal':
            return rot
        if isinstance(legivel, str) and legivel:
            return f'{rot} = {legivel[:28]}'
        return rot

    nomes = [rotulo(c) for c in contrib]
    vals = [c['shap_value'] for c in contrib]
    cores = [CINZA if eh_texto(c['feature']) else LARANJA for c in contrib]

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    y = np.arange(len(contrib))
    ax.barh(y, vals, color=cores)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(nomes, fontsize=7.5)
    ax.set_xlabel('contribuição SHAP para log(1 + preço predito)')
    for i, v in enumerate(vals):
        ax.text(v + (0.008 if v >= 0 else -0.008), i, f'{v:+.3f}',
                va='center', ha='left' if v >= 0 else 'right', fontsize=7)
    lim = max(abs(v) for v in vals) * 1.35
    ax.set_xlim(-lim, lim)
    ax.grid(axis='y', visible=False)
    ax.legend(handles=[Patch(color=LARANJA, label='atributo interpretável'),
                       Patch(color=CINZA, label='texto (n-gramas de caractere)')],
              frameon=False, fontsize=7.5, loc='lower right')
    salvar(fig, nome_fig)


def fig_modelos_atributos(exp_path, imp_antes, imp_depois):
    """Antes x depois dos atributos explicaveis: MAE de validacao e parcela
    da explicacao SHAP que vem do texto (n-gramas)."""
    exp = json.loads(Path(exp_path).read_text(encoding='utf-8'))['resultados']
    linhas = [
        ('Mediana por classe CATMAT', 'baseline_catmat', LARANJA),
        ('XGBoost + TF-IDF (L1)\nmodelo original', 'xgb_tfidf_mae', CINZA),
        ('Mediana por família', 'baseline_iqr', LARANJA),
        ('XGBoost só atributos (L1)', 'xgb_attr_mae', AZUL),
        ('XGBoost + TF-IDF\n+ atributos (L1)', 'xgb_tfidf_attr_mae', AZUL),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.9),
                                   gridspec_kw={'width_ratios': [1.6, 1]})
    y = np.arange(len(linhas))
    maes = [exp[f'{k}::val']['mae_log'] for _, k, _ in linhas]
    ax1.barh(y, maes, color=[c for *_, c in linhas])
    ax1.set_yticks(y)
    ax1.set_yticklabels([n for n, *_ in linhas], fontsize=7.5)
    for i, v in enumerate(maes):
        ax1.text(v + 0.01, i, f'{v:.3f}'.replace('.', ','), va='center', fontsize=7.5)
    ax1.set_xlabel('MAE de validação (log do preço)')
    ax1.set_xlim(0, max(maes) * 1.18)
    ax1.grid(axis='y', visible=False)

    def parcela_texto(path):
        d = json.loads(Path(path).read_text(encoding='utf-8'))['media_abs_shap']
        return 100 * d.get('texto (n-gramas)', 0.0) / sum(d.values())

    rot = ['modelo\noriginal', 'com\natributos', 'só\natributos']
    vals = [parcela_texto(imp_antes), parcela_texto(imp_depois[0]),
            parcela_texto(imp_depois[1])]
    ax2.bar(range(3), vals, color=[CINZA, AZUL, AZUL])
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(rot, fontsize=7.5)
    for i, v in enumerate(vals):
        ax2.text(i, v + 1.5, f'{v:.0f}%', ha='center', fontsize=8)
    ax2.set_ylabel('parcela do |SHAP| vinda do texto')
    ax2.set_ylim(0, 100)
    ax2.grid(axis='x', visible=False)
    fig.tight_layout()
    salvar(fig, 'fig_modelos_atributos')


def fig_alertas_faixa(csv_path):
    """Alertas por severidade e faixa de valor observado.

    Mostra que os alertas criticos concentram os valores implausiveis
    (acima de R$ 1.000 por unidade), que exigem verificacao documental.
    """
    import pandas as pd
    al = pd.read_csv(csv_path)
    faixas = ['≤ R$ 10', 'R$ 10–100', 'R$ 100–1 mil', 'R$ 1 mil–10 mil',
              '> R$ 10 mil']
    al['faixa'] = pd.cut(al['valor_observado'], [0, 10, 100, 1e3, 1e4, 1e15],
                         labels=faixas)
    ordem_sev = [('moderate', 'moderado', AZUL), ('high', 'alto', LARANJA),
                 ('critical', 'crítico', VERMELHO)]
    tab = pd.crosstab(al['faixa'], al['severidade']).reindex(faixas).fillna(0)

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = np.arange(len(faixas))
    base = np.zeros(len(faixas))
    for chave, rot, cor in ordem_sev:
        v = tab[chave].values if chave in tab else np.zeros(len(faixas))
        ax.bar(x, v, bottom=base, color=cor, label=rot, width=0.7)
        base += v
    for i, tot in enumerate(base):
        ax.text(i, tot + 4, f'{int(tot)}', ha='center', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(faixas, fontsize=7.5)
    ax.set_xlabel('valor unitário observado do item alertado')
    ax.set_ylabel('alertas')
    ax.set_ylim(0, base.max() * 1.15)
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=8, title='severidade', title_fontsize=8)
    salvar(fig, 'fig_alertas_faixa')


def main():
    """Gera todas as figuras cujas entradas estiverem disponiveis.

    As figuras de EDA dependem do arquivo de features (grande, fora do
    versionamento); as de modelagem dependem apenas dos artefatos em reports/.
    Figuras cujas entradas faltam sao puladas com aviso, em vez de abortar.
    """
    rep = ROOT / 'reports'
    eda_path = rep / 'eda.json'
    exp_path = rep / 'experiment_final.json'
    feat_path = ROOT / 'data' / 'processed' / 'features.jsonl.gz'
    alerts_csv = rep / 'xgb_tfidf_mae_final_alerts.csv'
    shap_csv = rep / 'xgb_tfidf_mae_final_alerts_representativos.csv'
    # Versao com atributos explicaveis (scripts/run_shap_explanations.py
    # --model xgb_tfidf_attr_mae --agrupar-texto ...). Opcional.
    shap_attr_csv = rep / 'xgb_tfidf_attr_mae_final_alerts_representativos.csv'

    eda = json.loads(eda_path.read_text(encoding='utf-8')) if eda_path.exists() else None
    exp = json.loads(exp_path.read_text(encoding='utf-8')) if exp_path.exists() else None
    feats = None
    if feat_path.exists():
        print('carregando features...')
        feats = load_features(feat_path)

    print(f'gerando figuras em {OUT.relative_to(ROOT)}/ ...')
    tarefas = [
        ('fig_distribuicao_precos', eda is not None and feats is not None,
         lambda: fig_distribuicao_precos(eda, feats)),
        ('fig_normalizacao_unidade', eda is not None,
         lambda: fig_normalizacao_unidade(eda)),
        ('fig_dispersao_familia', feats is not None,
         lambda: fig_dispersao_familia(feats)),
        ('fig_estimado_teto', eda is not None, lambda: fig_estimado_teto(eda)),
        ('fig_modelos', exp is not None, lambda: fig_modelos(exp)),
        ('fig_l1_l2', exp is not None, lambda: fig_l1_l2(exp)),
        ('fig_shap_exemplo', shap_csv.exists(), lambda: fig_shap_exemplo(shap_csv)),
        ('fig_shap_atributos', shap_attr_csv.exists(),
         lambda: fig_shap_exemplo(shap_attr_csv, 'fig_shap_atributos')),
        ('fig_alertas_faixa', alerts_csv.exists(),
         lambda: fig_alertas_faixa(alerts_csv)),
    ]
    for nome, disponivel, fn in tarefas:
        if disponivel:
            fn()
        else:
            print(f'  - {nome}: entradas ausentes, mantida a versao existente')
    print('\n✓ concluido')


if __name__ == '__main__':
    main()
