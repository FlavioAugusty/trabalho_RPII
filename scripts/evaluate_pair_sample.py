#!/usr/bin/env python3
"""
Avalia a qualidade da padronizacao sobre a amostra de pares rotulada.

Calcula, conforme o plano de projeto (Secao 4.5):

1. kappa de Cohen entre os dois anotadores -- valida se a tarefa e bem definida
   o suficiente para que a rotulagem seja confiavel. Sem isso, o F1 mede
   concordancia com o ruido de um anotador.
2. F1-Score pareado do sistema de padronizacao contra o rotulo consolidado
   (gold), alem de precisao, revocacao e acuracia.
3. Quebra das metricas por faixa de similaridade, que e onde se ve se o erro do
   sistema esta concentrado na zona de fronteira.

Interpretacao do kappa (Landis & Koch, 1977):
    < 0,00  pior que o acaso     0,00-0,20  leve
    0,21-0,40  razoavel          0,41-0,60  moderada
    0,61-0,80  substancial       0,81-1,00  quase perfeita

Uso:
    python scripts/evaluate_pair_sample.py
    python scripts/evaluate_pair_sample.py --input data/processed/pares_padronizacao.csv
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def cohen_kappa(a, b):
    """kappa de Cohen para dois rotuladores binarios.

    kappa = (Po - Pe) / (1 - Pe), com Po = concordancia observada e
    Pe = concordancia esperada pelo acaso.
    """
    n = len(a)
    if n == 0:
        return None

    po = sum(1 for x, y in zip(a, b) if x == y) / n

    # Concordancia esperada a partir das marginais de cada anotador
    pe = 0.0
    for label in (0, 1):
        pa = sum(1 for x in a if x == label) / n
        pb = sum(1 for y in b if y == label) / n
        pe += pa * pb

    if pe == 1.0:
        # Ambos usaram um unico rotulo: kappa indefinido
        return None
    return (po - pe) / (1 - pe)


def interpret_kappa(k):
    if k is None:
        return 'indefinido (marginais degeneradas)'
    if k < 0:
        return 'pior que o acaso'
    if k <= 0.20:
        return 'concordancia leve'
    if k <= 0.40:
        return 'concordancia razoavel'
    if k <= 0.60:
        return 'concordancia moderada'
    if k <= 0.80:
        return 'concordancia substancial'
    return 'concordancia quase perfeita'


def prf(pred, gold):
    """Precisao, revocacao, F1 e acuracia para a classe positiva (mesmo produto)."""
    tp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (tp + tn) / len(pred) if pred else 0.0

    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precisao': precision, 'revocacao': recall,
            'f1': f1, 'acuracia': acc, 'n': len(pred)}


def parse_label(raw):
    """Converte a celula do CSV em 0/1, ou None se nao rotulada."""
    if raw is None:
        return None
    txt = str(raw).strip().lower()
    if txt in ('1', 'sim', 's', 'true', 'y', 'yes'):
        return 1
    if txt in ('0', 'nao', 'não', 'n', 'false', 'no'):
        return 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='data/processed/pares_padronizacao.csv')
    ap.add_argument('--output', default='reports/padronizacao_f1_kappa.json')
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"❌ Arquivo nao encontrado: {path}")
        print("   Gere a amostra antes: python scripts/build_pair_sample.py")
        raise SystemExit(1)

    rows = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter=';'):
            rows.append(row)

    total = len(rows)
    print(f"Pares no arquivo: {total}")

    a1 = [parse_label(r.get('rotulo_anotador_1')) for r in rows]
    a2 = [parse_label(r.get('rotulo_anotador_2')) for r in rows]
    n1 = sum(1 for x in a1 if x is not None)
    n2 = sum(1 for x in a2 if x is not None)

    print(f"  rotulados pelo anotador 1: {n1}")
    print(f"  rotulados pelo anotador 2: {n2}")

    if n1 == 0 and n2 == 0:
        print("\n⚠️  Nenhum rotulo manual preenchido -- nada a avaliar.")
        print("   As colunas `rotulo_anotador_1` e `rotulo_anotador_2` devem ser")
        print("   preenchidas manualmente, de forma independente, com 0 ou 1.")
        print("\n   O script nao gera rotulos: o kappa de Cohen so tem sentido")
        print("   sobre duas anotacoes humanas independentes.")
        raise SystemExit(0)

    payload = {'n_pares_total': total,
               'n_rotulados_anotador_1': n1,
               'n_rotulados_anotador_2': n2}

    # ------------------------------------------------ concordancia (kappa)
    both = [(x, y, r) for x, y, r in zip(a1, a2, rows)
            if x is not None and y is not None]
    gold = [None] * total

    if both:
        xs = [x for x, _, _ in both]
        ys = [y for _, y, _ in both]
        k = cohen_kappa(xs, ys)
        concordancia = sum(1 for x, y in zip(xs, ys) if x == y) / len(both)

        print(f"\n{'=' * 62}\nCONCORDANCIA ENTRE ANOTADORES\n{'=' * 62}")
        print(f"  pares com dupla anotacao : {len(both)}")
        print(f"  concordancia observada   : {100 * concordancia:.1f}%")
        print(f"  kappa de Cohen           : "
              f"{'n/d' if k is None else f'{k:.4f}'}  ({interpret_kappa(k)})")
        print(f"  discordancias            : {len(both) - sum(1 for x, y in zip(xs, ys) if x == y)}")

        payload['n_dupla_anotacao'] = len(both)
        payload['concordancia_observada'] = concordancia
        payload['kappa_cohen'] = k
        payload['kappa_interpretacao'] = interpret_kappa(k)

        # Gold: consenso. Discordancias ficam de fora (exigem adjudicacao),
        # o que e mais honesto do que desempatar por regra arbitraria.
        for i, (x, y) in enumerate(zip(a1, a2)):
            if x is not None and y is not None and x == y:
                gold[i] = x
    else:
        print("\n⚠️  Nenhum par tem as DUAS anotacoes -- kappa nao calculavel.")
        # Com um unico anotador, usa-se o que existe, sinalizando a limitacao.
        for i, (x, y) in enumerate(zip(a1, a2)):
            gold[i] = x if x is not None else y
        payload['kappa_cohen'] = None
        payload['kappa_interpretacao'] = 'nao calculavel (anotacao unica)'

    # -------------------------------------------------------- F1 pareado
    evaluable = [(int(r['predicao_sistema']), g, r)
                 for r, g in zip(rows, gold) if g is not None]

    if not evaluable:
        print("\n⚠️  Nenhum par com rotulo consolidado. F1 nao calculavel.")
        print("   (todas as duplas anotacoes divergiram, ou faltam rotulos)")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        raise SystemExit(0)

    preds = [p for p, _, _ in evaluable]
    golds = [g for _, g, _ in evaluable]

    overall = prf(preds, golds)
    print(f"\n{'=' * 62}\nF1 PAREADO DA PADRONIZACAO (vs. rotulo consolidado)\n{'=' * 62}")
    print(f"  pares avaliados : {overall['n']}")
    print(f"  positivos (gold): {sum(golds)} ({100 * sum(golds) / len(golds):.1f}%)")
    print(f"  precisao        : {overall['precisao']:.4f}")
    print(f"  revocacao       : {overall['revocacao']:.4f}")
    print(f"  F1              : {overall['f1']:.4f}")
    print(f"  acuracia        : {overall['acuracia']:.4f}")
    print(f"  TP={overall['tp']}  FP={overall['fp']}  FN={overall['fn']}  TN={overall['tn']}")
    payload['global'] = overall

    # --------------------------------------------- quebra por faixa de sim.
    by_band = defaultdict(lambda: ([], []))
    for p, g, r in evaluable:
        band = r.get('faixa_similaridade', '?')
        by_band[band][0].append(p)
        by_band[band][1].append(g)

    print(f"\n{'=' * 62}\nPOR FAIXA DE SIMILARIDADE\n{'=' * 62}")
    print(f"{'faixa':<12}{'n':>5}{'gold+':>7}{'prec':>8}{'rev':>8}{'F1':>8}")
    print('-' * 62)
    band_payload = {}
    for band in sorted(by_band):
        p_list, g_list = by_band[band]
        m = prf(p_list, g_list)
        band_payload[band] = m
        print(f"{band:<12}{m['n']:>5}{sum(g_list):>7}"
              f"{m['precisao']:>8.3f}{m['revocacao']:>8.3f}{m['f1']:>8.3f}")
    payload['por_faixa'] = band_payload

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Resultados salvos em {out}")


if __name__ == '__main__':
    main()
