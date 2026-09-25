#!/usr/bin/env python3
"""
Monta a lista de triagem manual dos itens de preco implausivel.

Motivacao
---------
A analise exploratoria encontra itens com preco unitario absurdo para material
de escritorio (um clipe a R$ 1,98 milhao por unidade). E tentador classifica-los
como erro de digitacao, mas **os dados abertos nao permitem essa conclusao**: o
esclarecimento pode estar no edital, que a API de itens nao expoe. Um valor
aparentemente absurdo pode ser:

  (a) erro de lancamento (valor total no campo de valor unitario);
  (b) item que na verdade e um LOTE, precificado globalmente e registrado
      como "1 unidade";
  (c) unidade de fornecimento cuja semantica difere da literal (ex. "Milheiro");
  (d) preco legitimo de item atipico dentro da familia.

Distinguir (a) de (b), (c) e (d) exige leitura do edital. Este script produz o
material para essa verificacao: para cada item suspeito, um diagnostico
automatico do que e verificavel nos proprios dados, mais o link do PNCP para
inspecao humana.

Diagnostico automatico
----------------------
O sinal mais informativo disponivel e a COERENCIA INTERNA do registro:

  - estimado ~= resultado  -> os dois campos concordam, logo nao e erro de
    digitacao isolado em um deles; aponta para (b) ou (c)
  - estimado << resultado  -> divergencia real entre planejado e contratado;
    candidato genuino a sobrepreco ou a erro no campo de resultado
  - total ~= unitario * qtd -> aritmetica do registro fecha

Uso:
    python scripts/build_anomaly_triage.py --limiar 10000
"""

import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pncp_url(id_contratacao: str) -> str:
    """Constroi a URL publica do edital no PNCP.

    O identificador vem no formato "CNPJ-1-SEQUENCIAL/ANO"
    (ex. "00038166000105-1-000259/2025") e a pagina publica do PNCP segue
    /app/editais/{cnpj}/{ano}/{sequencial sem zeros a esquerda}.
    """
    if not id_contratacao:
        return ''
    m = re.match(r'^(\d{14})-\d+-(\d+)/(\d{4})$', id_contratacao.strip())
    if not m:
        return ''
    cnpj, seq, ano = m.groups()
    return f'https://pncp.gov.br/app/editais/{cnpj}/{ano}/{int(seq)}'


def diagnose(d: dict) -> str:
    """Classifica a coerencia interna do registro (nao julga o preco)."""
    est = d.get('valorUnitarioEstimado')
    res = d.get('valorUnitarioResultado')
    qtd = d.get('quantidade')
    tot = d.get('valorTotalResultado')

    notas = []

    if est and res and est > 0:
        razao = res / est
        if 0.98 <= razao <= 1.02:
            notas.append('estimado==resultado (registro coerente; '
                         'NAO e erro isolado de digitacao)')
        elif razao > 1.5:
            notas.append(f'resultado {razao:.1f}x o estimado '
                         '(divergencia real planejado/contratado)')
        else:
            notas.append(f'razao resultado/estimado={razao:.2f}')
    else:
        notas.append('sem valor estimado comparavel')

    if res and qtd and tot:
        esperado = res * qtd
        if esperado > 0 and abs(tot - esperado) / esperado < 0.01:
            notas.append('aritmetica fecha (total=unitario*qtd)')
        else:
            notas.append('aritmetica NAO fecha')

    unidade = (d.get('unidadeMedida') or '').strip()
    if re.search(r'\bmilheiro\b', unidade, re.IGNORECASE):
        notas.append('unidade MILHEIRO (preco por mil)')
    elif re.search(r'\d', unidade):
        notas.append(f'unidade com quantidade embutida: {unidade!r}')
    if qtd == 1:
        notas.append('quantidade=1 (possivel lote lancado como unidade)')

    return '; '.join(notas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default='data/raw/compras_itens_contratacao')
    ap.add_argument('--limiar', type=float, default=10000.0,
                    help='Valor unitario acima do qual o item entra na triagem')
    ap.add_argument('--output', default='reports/triagem_anomalias.csv')
    args = ap.parse_args()

    suspeitos = []
    total = 0
    for f in sorted(Path(args.raw_dir).rglob('*.jsonl.gz')):
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            d = json.loads(line)
            total += 1
            v = d.get('valorUnitarioResultado')
            if v and v > args.limiar:
                suspeitos.append(d)

    suspeitos.sort(key=lambda x: -x['valorUnitarioResultado'])
    print(f"itens analisados : {total:,}")
    print(f"acima de R$ {args.limiar:,.2f}/unidade : {len(suspeitos):,} "
          f"({100 * len(suspeitos) / total:.3f}%)")

    # Quantos tem registro internamente coerente?
    coerentes = 0
    for d in suspeitos:
        est, res = d.get('valorUnitarioEstimado'), d.get('valorUnitarioResultado')
        if est and res and est > 0 and 0.98 <= res / est <= 1.02:
            coerentes += 1
    print(f"com estimado == resultado : {coerentes:,} "
          f"({100 * coerentes / len(suspeitos):.1f}% dos suspeitos)")
    print("  -> nesses, os dois campos concordam: a hipotese de erro de")
    print("     digitacao isolado nao se sustenta, e a verificacao no edital")
    print("     passa a ser necessaria.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh, delimiter=';')
        w.writerow([
            'valor_unitario_resultado', 'valor_unitario_estimado',
            'quantidade', 'valor_total_resultado',
            'unidade_medida', 'pdm', 'orgao_cnpj',
            'diagnostico_automatico', 'link_pncp',
            'id_contratacao_pncp', 'descricao',
            'veredicto_manual', 'observacao_manual',
        ])
        for d in suspeitos:
            w.writerow([
                f"{d.get('valorUnitarioResultado') or 0:.2f}",
                f"{d.get('valorUnitarioEstimado') or 0:.2f}",
                d.get('quantidade'),
                f"{d.get('valorTotalResultado') or 0:.2f}",
                d.get('unidadeMedida'),
                d.get('nomePdm'),
                d.get('orgaoEntidadeCnpj'),
                diagnose(d),
                pncp_url(d.get('idContratacaoPNCP') or ''),
                d.get('idContratacaoPNCP'),
                (d.get('descricaodetalhada') or '')[:250],
                '', '',  # preenchimento humano
            ])

    print(f"\n✓ Triagem salva em {out}")
    print("  Colunas `veredicto_manual` e `observacao_manual` para preenchimento")
    print("  apos consulta ao edital pelo link do PNCP.")
    print("  Veredictos sugeridos: erro_lancamento | lote_global | unidade_atipica |")
    print("                        preco_legitimo | indeterminado")


if __name__ == '__main__':
    main()
