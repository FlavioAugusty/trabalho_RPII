#!/usr/bin/env python3
"""
Analise exploratoria dos dados, para a secao de resultados preliminares.

Produz as evidencias quantitativas que sustentam (ou contestam) as premissas do
trabalho, gravando tudo em reports/eda.json e imprimindo um resumo legivel:

  1. Volume e cobertura ao longo do pipeline
  2. Heterogeneidade das descricoes -- a premissa central do trabalho
  3. Efeito da sanitizacao lexica sobre o vocabulario
  4. Efeito da normalizacao da unidade de fornecimento sobre a comparabilidade
  5. Distribuicao do preco unitario normalizado
  6. Qualidade do dado: precos implausiveis
  7. O preco estimado como teto vinculante
  8. Dispersao de preco DENTRO da familia -- o espaco onde o sobrepreco vive

Uso:
    python scripts/run_eda.py
"""

import argparse
import gzip
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))


def load_jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def quantis(vals, qs=(1, 5, 25, 50, 75, 95, 99)):
    if not vals:
        return {}
    arr = np.array(vals, dtype=float)
    return {f'p{q}': float(np.percentile(arr, q)) for q in qs}


def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default='data/raw/compras_itens_contratacao')
    ap.add_argument('--normalized', default='data/interim/items_normalized.jsonl.gz')
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--sanitized', default='data/interim/items_sanitized.jsonl.gz')
    ap.add_argument('--output', default='reports/eda.json')
    args = ap.parse_args()

    out = {}

    # ------------------------------------------------- 1. volume e cobertura
    section('1. VOLUME E COBERTURA')
    raw_total = 0
    por_classe = Counter()
    por_mes_pub = Counter()
    com_resultado = 0
    sigiloso = 0
    est_e_res = []
    for f in sorted(Path(args.raw_dir).rglob('*.jsonl.gz')):
        classe = f.parent.name
        for d in load_jsonl(f):
            raw_total += 1
            por_classe[classe] += 1
            por_mes_pub[f.stem.replace('.jsonl', '')] += 1
            if d.get('temResultado'):
                com_resultado += 1
            if d.get('orcamentoSigiloso'):
                sigiloso += 1
            est, res = d.get('valorUnitarioEstimado'), d.get('valorUnitarioResultado')
            if est and res and est > 0 and res > 0:
                est_e_res.append(res / est)

    print(f"  itens brutos                : {raw_total:,}")
    print(f"  com resultado homologado    : {com_resultado:,} ({pct(com_resultado, raw_total):.1f}%)")
    print(f"  orcamento sigiloso          : {sigiloso:,} ({pct(sigiloso, raw_total):.1f}%)")
    for c, n in sorted(por_classe.items()):
        print(f"    {c:<14} {n:>7,} ({pct(n, raw_total):>5.1f}%)")
    out['volume'] = {
        'itens_brutos': raw_total,
        'com_resultado': com_resultado,
        'pct_com_resultado': pct(com_resultado, raw_total),
        'orcamento_sigiloso': sigiloso,
        'por_classe': dict(por_classe),
        'n_particoes_mensais': len(por_mes_pub),
    }

    # --------------------------------- 2. heterogeneidade das descricoes
    section('2. HETEROGENEIDADE DAS DESCRICOES (premissa central)')
    itens = list(load_jsonl(args.features))
    n = len(itens)
    print(f"  itens na janela temporal    : {n:,}")

    desc_por_pdm = defaultdict(set)
    itens_por_pdm = Counter()
    for it in itens:
        pdm = it.get('catmat_nome_pdm') or '(sem PDM)'
        desc_por_pdm[pdm].add((it.get('descricao_bruta') or '').strip().upper())
        itens_por_pdm[pdm] += 1

    # Razao descricoes distintas / itens, nas familias com massa
    grandes = [(p, c) for p, c in itens_por_pdm.most_common(15) if p != '(sem PDM)']
    print(f"\n  {'familia (PDM)':<30}{'itens':>8}{'descr.':>8}{'razao':>8}")
    print(f"  {'-' * 54}")
    het = {}
    for p, c in grandes:
        d = len(desc_por_pdm[p])
        het[p] = {'itens': c, 'descricoes_distintas': d, 'razao': d / c}
        print(f"  {p[:29]:<30}{c:>8,}{d:>8,}{d / c:>8.2f}")

    total_desc = len({(i.get('descricao_bruta') or '').strip().upper() for i in itens})
    print(f"\n  descricoes distintas (total): {total_desc:,} para {n:,} itens "
          f"({total_desc / n:.2f} por item)")
    print(f"  familias (PDM) distintas    : {len(itens_por_pdm):,}")
    out['heterogeneidade'] = {
        'itens': n,
        'descricoes_distintas': total_desc,
        'razao_descricoes_por_item': total_desc / n,
        'familias_pdm': len(itens_por_pdm),
        'por_familia_top15': het,
    }

    # ---------------------------------------- 3. sanitizacao e vocabulario
    section('3. EFEITO DA SANITIZACAO LEXICA')
    vocab_bruto, vocab_limpo = set(), set()
    n_san = 0
    for d in load_jsonl(args.sanitized):
        n_san += 1
        vocab_bruto.update((d.get('descricao_bruta') or '').lower().split())
        vocab_limpo.update(d.get('tokens_limpos') or [])
    print(f"  itens sanitizados           : {n_san:,}")
    print(f"  vocabulario bruto           : {len(vocab_bruto):,} termos")
    print(f"  vocabulario sanitizado      : {len(vocab_limpo):,} termos")
    print(f"  reducao                     : "
          f"{pct(len(vocab_bruto) - len(vocab_limpo), len(vocab_bruto)):.1f}%")
    out['sanitizacao'] = {
        'vocab_bruto': len(vocab_bruto),
        'vocab_limpo': len(vocab_limpo),
        'reducao_pct': pct(len(vocab_bruto) - len(vocab_limpo), len(vocab_bruto)),
    }

    # -------------------------------- 4. normalizacao da unidade
    section('4. NORMALIZACAO DA UNIDADE DE FORNECIMENTO')
    fontes = Counter()
    com_multiplicador = []
    unid = Counter()
    n_norm = 0
    for d in load_jsonl(args.normalized):
        n_norm += 1
        fontes[d.get('unidade_fonte')] += 1
        unid[d.get('unidade_normalizada')] += 1
        fator = d.get('fator_conversao') or 1.0
        if fator != 1.0:
            com_multiplicador.append((d.get('valorUnitarioResultado'),
                                      d.get('valor_unitario_normalizado'), fator))
    print(f"  itens normalizados          : {n_norm:,}")
    for k, v in fontes.most_common():
        print(f"    fonte {str(k):<16} {v:>7,} ({pct(v, n_norm):>5.1f}%)")
    print(f"\n  com multiplicador aplicado  : {len(com_multiplicador):,} "
          f"({pct(len(com_multiplicador), n_norm):.1f}%)")
    if com_multiplicador:
        obs = [a for a, _, _ in com_multiplicador]
        nor = [b for _, b, _ in com_multiplicador]
        fat = [c for _, _, c in com_multiplicador]
        print(f"    mediana observada         : R$ {st.median(obs):>12.4f}")
        print(f"    mediana normalizada       : R$ {st.median(nor):>12.4f}")
        print(f"    fator mediano             : {st.median(fat):>12.1f}x")
    print(f"\n  unidades canonicas (top 5):")
    for u, c in unid.most_common(5):
        print(f"    {str(u):<14} {c:>7,} ({pct(c, n_norm):>5.1f}%)")
    out['normalizacao_unidade'] = {
        'itens': n_norm,
        'fontes': {str(k): v for k, v in fontes.items()},
        'com_multiplicador': len(com_multiplicador),
        'pct_com_multiplicador': pct(len(com_multiplicador), n_norm),
        'mediana_observada': st.median([a for a, _, _ in com_multiplicador]) if com_multiplicador else None,
        'mediana_normalizada': st.median([b for _, b, _ in com_multiplicador]) if com_multiplicador else None,
        'fator_mediano': st.median([c for _, _, c in com_multiplicador]) if com_multiplicador else None,
        'unidades_top5': {str(u): c for u, c in unid.most_common(5)},
    }

    # ------------------------------------------- 5. distribuicao de precos
    section('5. DISTRIBUICAO DO PRECO UNITARIO NORMALIZADO')
    precos = [it['valor_unitario_normalizado'] for it in itens
              if it.get('valor_unitario_normalizado')]
    q = quantis(precos)
    for k, v in q.items():
        print(f"    {k:<5} R$ {v:>14.4f}")
    print(f"    media R$ {st.mean(precos):>14.4f}")
    print(f"    max   R$ {max(precos):>14.2f}")
    print(f"    razao p99/p50: {q['p99'] / q['p50']:,.0f}x")
    out['precos'] = {'quantis': q, 'media': st.mean(precos), 'max': max(precos),
                     'razao_p99_p50': q['p99'] / q['p50']}

    # -------------------------------------- 6. qualidade: precos implausiveis
    section('6. QUALIDADE DO DADO -- PRECOS IMPLAUSIVEIS')
    # Material de escritorio acima de R$ 10 mil por unidade canonica e
    # implausivel: indica valor total lancado no campo de valor unitario.
    faixas = [(1e6, 'acima de R$ 1.000.000'), (1e5, 'acima de R$ 100.000'),
              (1e4, 'acima de R$ 10.000'), (1e3, 'acima de R$ 1.000')]
    for lim, rot in faixas:
        c = sum(1 for p in precos if p > lim)
        print(f"    {rot:<26} {c:>6,} ({pct(c, len(precos)):>5.2f}%)")
    baratos = sum(1 for p in precos if p < 0.01)
    print(f"    abaixo de R$ 0,01          {baratos:>6,} ({pct(baratos, len(precos)):>5.2f}%)")

    extremos = sorted(itens, key=lambda i: -(i.get('valor_unitario_normalizado') or 0))[:5]
    print(f"\n  5 maiores precos unitarios (indicio de erro de lancamento):")
    for it in extremos:
        print(f"    R$ {it['valor_unitario_normalizado']:>14.2f}  qtd={it.get('quantidade_contratada')}"
              f"  {(it.get('catmat_nome_pdm') or '')[:22]:<22} "
              f"{(it.get('descricao_bruta') or '')[:44]}")
    out['qualidade'] = {
        'acima_1M': sum(1 for p in precos if p > 1e6),
        'acima_100k': sum(1 for p in precos if p > 1e5),
        'acima_10k': sum(1 for p in precos if p > 1e4),
        'acima_1k': sum(1 for p in precos if p > 1e3),
        'abaixo_1centavo': baratos,
        'top5_extremos': [
            {'preco': it['valor_unitario_normalizado'],
             'quantidade': it.get('quantidade_contratada'),
             'pdm': it.get('catmat_nome_pdm'),
             'descricao': (it.get('descricao_bruta') or '')[:120]}
            for it in extremos],
    }

    # ------------------------------------- 7. estimado como teto vinculante
    section('7. PRECO ESTIMADO COMO TETO VINCULANTE')
    qr = quantis(est_e_res)
    print(f"  razao resultado/estimado (n={len(est_e_res):,}):")
    for k, v in qr.items():
        print(f"    {k:<5} {v:>8.3f}")
    acima = sum(1 for r in est_e_res if r > 1.0)
    print(f"  media {st.mean(est_e_res):.3f}")
    print(f"\n  resultado ACIMA do estimado : {acima:,} ({pct(acima, len(est_e_res)):.2f}%)")
    print(f"  desconto mediano do certame : {100 * (1 - qr['p50']):.1f}%")
    print("\n  LEITURA: o estimado funciona como teto -- P90 a P99 saturam em 1,000.")
    print("  Logo o eventual sobrepreco esta embutido na ESTIMATIVA feita no")
    print("  planejamento, nao no desconto obtido no certame.")
    out['estimado_vs_resultado'] = {
        'n': len(est_e_res), 'quantis': qr, 'media': st.mean(est_e_res),
        'n_acima_estimado': acima, 'pct_acima_estimado': pct(acima, len(est_e_res)),
        'desconto_mediano_pct': 100 * (1 - qr['p50']),
    }

    # ------------------------------ 8. dispersao dentro da familia
    section('8. DISPERSAO DE PRECO DENTRO DA FAMILIA (onde o sobrepreco vive)')
    grupos = defaultdict(list)
    for it in itens:
        p = it.get('valor_unitario_normalizado')
        if not p or p <= 0:
            continue
        chave = (it.get('catmat_codigo_pdm') or '?',
                 (it.get('unidade_normalizada') or '').upper())
        grupos[chave].append(p)

    razoes = []
    for chave, vals in grupos.items():
        if len(vals) < 20:
            continue
        p50, p95 = np.percentile(vals, [50, 95])
        if p50 > 0:
            razoes.append((p95 / p50, chave, len(vals)))
    razoes.sort(reverse=True)

    print(f"  familias com n>=20          : {len(razoes):,}")
    if razoes:
        vals_r = [r for r, _, _ in razoes]
        print(f"  razao P95/P50 intrafamilia  : mediana {st.median(vals_r):.1f}x | "
              f"media {st.mean(vals_r):.1f}x | max {max(vals_r):,.0f}x")
        print(f"\n  5 familias de maior dispersao interna:")
        for r, chave, cnt in razoes[:5]:
            print(f"    {r:>10,.0f}x  n={cnt:>5,}  pdm={chave[0]:<8} unid={chave[1]}")
        print("\n  LEITURA: mesmo DENTRO da mesma familia e unidade canonica, a")
        print("  dispersao e alta -- o que justifica estimar o preco de forma")
        print("  condicional, e nao apenas comparar contra a mediana do grupo.")
        out['dispersao_intrafamilia'] = {
            'n_familias': len(razoes),
            'razao_p95_p50_mediana': st.median(vals_r),
            'razao_p95_p50_media': st.mean(vals_r),
            'razao_p95_p50_max': max(vals_r),
        }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n✓ Resultados salvos em {args.output}")


if __name__ == '__main__':
    main()
