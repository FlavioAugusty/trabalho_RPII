#!/usr/bin/env python3
"""
Monta a amostra de pares para avaliacao da qualidade da padronizacao.

O plano de projeto (Secao 4.5) preve avaliar a padronizacao isoladamente por
F1-Score pareado sobre "uma amostra de 500 pares rotulados manualmente e de
forma independente" pela dupla, com concordancia medida pelo kappa de Cohen.

Este script produz o INSTRUMENTO de anotacao. Ele NAO rotula nada: as colunas
`rotulo_anotador_1` e `rotulo_anotador_2` saem vazias, para preenchimento
manual e independente. Rotulo automatico aqui invalidaria justamente a medida
de concordancia que o metodo exige.

Tarefa do anotador
------------------
Para cada par de descricoes, responder se os dois registros designam o MESMO
produto para fins de comparacao de preco:
    1 = mesmo produto     0 = produtos diferentes
Preencher a coluna correspondente ao seu numero de anotador e nao consultar a
coluna do outro.

Amostragem estratificada
------------------------
Pares aleatorios seriam ~100% negativos e nao mediriam nada. A amostra e
estratificada por faixa de similaridade de cosseno (TF-IDF de n-gramas de
caractere), concentrando o esforco de anotacao na zona de fronteira, onde a
padronizacao de fato erra:

    faixa            interpretacao esperada
    [0,90 - 1,00]    quase identicos (positivos faceis)
    [0,75 - 0,90)    variacao de redacao (zona critica)
    [0,60 - 0,75)    fronteira (zona critica)
    [0,45 - 0,60)    provavelmente distintos
    [0,00 - 0,45)    claramente distintos (negativos faceis)

Uso:
    python scripts/build_pair_sample.py --features data/processed/features.jsonl.gz
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

# Faixas de similaridade e quantidade de pares por faixa (total 500).
BANDS = [
    ('0.90-1.00', 0.90, 1.001, 100),
    ('0.75-0.90', 0.75, 0.90, 100),
    ('0.60-0.75', 0.60, 0.75, 100),
    ('0.45-0.60', 0.45, 0.60, 100),
    ('0.00-0.45', 0.00, 0.45, 100),
]


def build_text(item: dict) -> str:
    """Texto usado na similaridade: tokens sanitizados + substantivo + specs."""
    parts = []
    tokens = item.get('tokens_limpos') or []
    if tokens:
        parts.append(' '.join(str(t) for t in tokens))
    if item.get('substantivo_canonico'):
        parts.append(str(item['substantivo_canonico']))
    specs = item.get('especificacao_tecnica') or {}
    parts.extend(str(v) for v in specs.values() if v)
    return ' '.join(parts).strip() or (item.get('descricao_bruta') or '')


def system_prediction(a: dict, b: dict) -> int:
    """Decisao do sistema de padronizacao: os dois itens sao o mesmo produto?

    Regra derivada dos artefatos que o pipeline produz:
      - mesmo `substantivo_canonico` (nucleo do objeto), E
      - mesma `unidade_normalizada` (comparar preco/folha com preco/unidade
        nao faz sentido), E
      - nenhuma especificacao tecnica em CONFLITO. Atributo ausente em um dos
        lados nao conta como conflito, apenas como informacao faltante.
    """
    sa = (a.get('substantivo_canonico') or '').strip().lower()
    sb = (b.get('substantivo_canonico') or '').strip().lower()
    if not sa or not sb or sa != sb:
        return 0

    ua = (a.get('unidade_normalizada') or '').strip().upper()
    ub = (b.get('unidade_normalizada') or '').strip().upper()
    if ua != ub:
        return 0

    specs_a = a.get('especificacao_tecnica') or {}
    specs_b = b.get('especificacao_tecnica') or {}
    for key in set(specs_a) & set(specs_b):
        va = str(specs_a[key]).strip().lower()
        vb = str(specs_b[key]).strip().lower()
        if va and vb and va != vb:
            return 0
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--output', default='data/processed/pares_padronizacao.csv')
    ap.add_argument('--pool-size', type=int, default=6000,
                    help='Itens amostrados para formar o pool de pares')
    ap.add_argument('--neighbors', type=int, default=12,
                    help='Vizinhos mais proximos por item na busca de pares')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    import gzip

    rng = np.random.default_rng(args.seed)

    print(f"Carregando {args.features}...")
    items = []
    with gzip.open(args.features, 'rt', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    print(f"  {len(items):,} itens")

    # Pool aleatorio: a matriz de similaridade completa em 79 mil itens seria
    # inviavel (6,2 bilhoes de pares).
    pool_size = min(args.pool_size, len(items))
    idx_pool = rng.choice(len(items), size=pool_size, replace=False)
    pool = [items[i] for i in idx_pool]
    print(f"  pool de {pool_size:,} itens para geracao de pares")

    texts = [build_text(it) for it in pool]

    print("Vetorizando (TF-IDF char 3-5)...")
    vec = TfidfVectorizer(analyzer='char', ngram_range=(3, 5),
                          max_features=20000, min_df=2, dtype=np.float32)
    X = vec.fit_transform(texts)
    print(f"  matriz {X.shape}")

    # Pares candidatos: vizinhos mais proximos (alta similaridade) + pares
    # aleatorios (para povoar as faixas baixas).
    print("Gerando pares candidatos...")
    candidates = {}  # (i,j) -> sim, com i<j para nao duplicar

    block = 512
    for start in range(0, pool_size, block):
        stop = min(start + block, pool_size)
        sims = cosine_similarity(X[start:stop], X)
        for row_i, global_i in enumerate(range(start, stop)):
            row = sims[row_i]
            row[global_i] = -1.0  # exclui o proprio item
            top = np.argpartition(-row, args.neighbors)[:args.neighbors]
            for j in top:
                if j == global_i:
                    continue
                key = (min(global_i, int(j)), max(global_i, int(j)))
                candidates.setdefault(key, float(row[j]))

    # Pares aleatorios para as faixas de baixa similaridade
    n_random = pool_size * 8
    ri = rng.integers(0, pool_size, size=n_random)
    rj = rng.integers(0, pool_size, size=n_random)
    for i, j in zip(ri, rj):
        if i == j:
            continue
        key = (int(min(i, j)), int(max(i, j)))
        if key in candidates:
            continue
        sim = float(cosine_similarity(X[key[0]], X[key[1]])[0, 0])
        candidates[key] = sim

    print(f"  {len(candidates):,} pares candidatos")

    # Estratificacao por faixa
    print("Estratificando...")
    by_band = {name: [] for name, *_ in BANDS}
    for (i, j), sim in candidates.items():
        for name, lo, hi, _ in BANDS:
            if lo <= sim < hi:
                by_band[name].append((i, j, sim))
                break

    selected = []
    for name, lo, hi, quota in BANDS:
        bucket = by_band[name]
        rng.shuffle(bucket)
        take = bucket[:quota]
        if len(take) < quota:
            print(f"  ⚠️  faixa {name}: apenas {len(take)} pares disponiveis "
                  f"(cota {quota})")
        selected.extend((name, i, j, sim) for i, j, sim in take)
        print(f"  faixa {name}: {len(take)} pares")

    rng.shuffle(selected)  # ordem aleatoria evita vies de fadiga do anotador

    # Escrita do instrumento
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_pred_pos = 0
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow([
            'par_id', 'faixa_similaridade', 'similaridade_cosseno',
            'descricao_A', 'descricao_B',
            'substantivo_A', 'substantivo_B',
            'unidade_A', 'unidade_B',
            'specs_A', 'specs_B',
            'preco_norm_A', 'preco_norm_B',
            'pdm_A', 'pdm_B',
            'predicao_sistema',
            'rotulo_anotador_1', 'rotulo_anotador_2',
        ])
        for n, (band, i, j, sim) in enumerate(selected, start=1):
            a, b = pool[i], pool[j]
            pred = system_prediction(a, b)
            n_pred_pos += pred
            w.writerow([
                n, band, f'{sim:.4f}',
                (a.get('descricao_bruta') or '')[:300],
                (b.get('descricao_bruta') or '')[:300],
                a.get('substantivo_canonico') or '',
                b.get('substantivo_canonico') or '',
                a.get('unidade_normalizada') or '',
                b.get('unidade_normalizada') or '',
                json.dumps(a.get('especificacao_tecnica') or {}, ensure_ascii=False),
                json.dumps(b.get('especificacao_tecnica') or {}, ensure_ascii=False),
                f"{a.get('valor_unitario_normalizado') or 0:.6f}",
                f"{b.get('valor_unitario_normalizado') or 0:.6f}",
                a.get('catmat_nome_pdm') or '',
                b.get('catmat_nome_pdm') or '',
                pred,
                '', '',  # rotulos manuais -- preenchimento humano
            ])

    print(f"\n✓ Instrumento de anotacao salvo em {out}")
    print(f"  pares: {len(selected)}")
    print(f"  predicao_sistema = 1 (mesmo produto) em {n_pred_pos} pares "
          f"({100 * n_pred_pos / len(selected):.1f}%)")
    print("\nPROXIMO PASSO (manual):")
    print("  1. Anotador 1 preenche a coluna `rotulo_anotador_1` (0 ou 1)")
    print("  2. Anotador 2 preenche `rotulo_anotador_2`, SEM ver a coluna anterior")
    print("  3. Rodar: python scripts/evaluate_pair_sample.py")
    print("\nNAO preencher os rotulos automaticamente: a medida de concordancia")
    print("(kappa de Cohen) exige duas anotacoes humanas independentes.")


if __name__ == '__main__':
    main()
