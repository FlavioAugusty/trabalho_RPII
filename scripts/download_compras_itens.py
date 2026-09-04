"""
Uso: python -m scripts.download_compras_itens [--force] [--meses N]  (a partir da raiz do projeto)

Carga INCREMENTAL: itens de contratacao (Lei 14.133/2021) para material de
escritorio (CATMAT 75, classes em config.py), particionados por
(codigo_classe, mes de dataInclusaoPncp) -- 4 classes x 12 meses = ate 48
particoes JSONL.gz em data/raw/compras_itens_contratacao/.

Cada particao tem seu proprio marcador .done: se a ingestao cair no meio (ex.
crash na classe 7520 do mes 05), reexecutar sem --force refaz so essa
particao, nao a base inteira. Rodar de novo mais tarde para pegar meses novos
e reprocessar so os que ainda faltam.

NOTA: o filtro de data e sobre dataInclusaoPncp (quando o item entrou no
PNCP), nao sobre a data de homologacao/resultado -- por isso itens recentes
podem vir com temResultado=false (ainda sem valorUnitarioResultado). Isso e
esperado e tratado nas fases seguintes do pipeline (Fase de features), nao
aqui na ingestao.
"""
from __future__ import annotations

import argparse
import calendar

from config import CATMAT_CLASSES_MATERIAL_ESCRITORIO, RAW_ITENS_DIR, janela_12_meses_fechados
from src.jsonl_store import write_jsonl_partition
from src.sources import compras_api


def _month_bounds(ano: int, mes: int) -> tuple[str, str]:
    ultimo_dia = calendar.monthrange(ano, mes)[1]
    return f"{ano:04d}-{mes:02d}-01", f"{ano:04d}-{mes:02d}-{ultimo_dia:02d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebaixar mesmo se a particao ja existir")
    parser.add_argument("--meses", type=int, default=12, help="quantos meses fechados mais recentes baixar")
    parser.add_argument(
        "--ate", type=str, default=None, metavar="YYYY-MM",
        help="ultimo mes fechado a incluir (sobrepoe o relogio do sistema -- "
             "usar se a data do sistema estiver dessincronizada do mundo real)",
    )
    args = parser.parse_args()

    ultimo_mes = None
    if args.ate:
        ano_str, mes_str = args.ate.split("-")
        ultimo_mes = (int(ano_str), int(mes_str))

    meses = janela_12_meses_fechados(ultimo_mes=ultimo_mes)[-args.meses:]
    total_geral = 0

    for codigo_classe in CATMAT_CLASSES_MATERIAL_ESCRITORIO:
        for ano, mes in meses:
            data_inicial, data_final = _month_bounds(ano, mes)
            nome_particao = f"classe_{codigo_classe}/{ano:04d}-{mes:02d}"
            dest = RAW_ITENS_DIR / f"{nome_particao}.jsonl.gz"

            registros = compras_api.consultar_itens_contratacoes(
                data_inclusao_pncp_inicial=data_inicial,
                data_inclusao_pncp_final=data_final,
                codigo_classe=codigo_classe,
            )
            n = write_jsonl_partition(registros, dest, force=args.force)
            if n == -1:
                print(f"[skip] classe {codigo_classe} {ano:04d}-{mes:02d}: ja baixado")
            else:
                print(f"[ok]   classe {codigo_classe} {ano:04d}-{mes:02d}: {n} itens -> {dest}")
                total_geral += n

    print(f"\nTotal de itens novos baixados nesta execucao: {total_geral}")


if __name__ == "__main__":
    main()
