"""
Uso: python -m scripts.download_compras_catalogo [--force]  (a partir da raiz do projeto)

Carga CADASTRAL (muda pouco, nao e particionada por tempo): UASG, orgaos, e o
catalogo CATMAT (grupo/classe/pdm/item + unidade de fornecimento oficial) para
o grupo "material de escritorio" (CATMAT 75, classes definidas em config.py).

Cada recorte vira 1 particao JSONL.gz em data/raw/compras_catalogo/, com
marcador .done -- reexecutar sem --force pula tudo que ja foi baixado.
"""
from __future__ import annotations

import argparse

from config import CATMAT_CLASSES_MATERIAL_ESCRITORIO, RAW_CATALOGO_DIR
from src.jsonl_store import partition_done, write_jsonl_partition
from src.sources import compras_api


def _dest(name: str):
    return RAW_CATALOGO_DIR / f"{name}.jsonl.gz"


def _run_partition(name: str, records, force: bool) -> None:
    dest = _dest(name)
    n = write_jsonl_partition(records, dest, force=force)
    if n == -1:
        print(f"[skip] {name}: ja baixado ({dest})")
    else:
        print(f"[ok]   {name}: {n} registros -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebaixar mesmo se ja existir localmente")
    args = parser.parse_args()

    _run_partition("uasg", compras_api.consultar_uasg(status_uasg=True), args.force)
    _run_partition("orgao", compras_api.consultar_orgao(status_orgao=True), args.force)

    _run_partition("grupo_material_75", compras_api.consultar_grupo_material(codigo_grupo=75), args.force)
    _run_partition("classe_material_grupo_75", compras_api.consultar_classe_material(codigo_grupo=75), args.force)

    names = ["pdm_material_escritorio", "item_material_escritorio"]
    if not args.force and all(partition_done(_dest(n)) for n in names):
        for n in names:
            print(f"[skip] {n}: ja baixado ({_dest(n)})")
    else:
        pdms: list[dict] = []
        itens: list[dict] = []
        for codigo_classe in CATMAT_CLASSES_MATERIAL_ESCRITORIO:
            pdms.extend(compras_api.consultar_pdm_material(codigo_classe=codigo_classe))
            itens.extend(compras_api.consultar_item_material(codigo_classe=codigo_classe))

        _run_partition("pdm_material_escritorio", iter(pdms), args.force)
        _run_partition("item_material_escritorio", iter(itens), args.force)

    # Catalogo COMPLETO de unidade de fornecimento por PDM (38 mil registros, ~jul/2026).
    # Baixado sem filtro (1 sweep paginado) em vez de 1 chamada por codigoPdm --
    # uma tentativa anterior de fazer isso PDM a PDM (centenas de chamadas
    # sequenciais) travou no meio por instabilidade de rede. O filtro para os
    # PDMs relevantes a material de escritorio fica para a fase de normalizacao
    # de unidade (src/units.py), por join local, nao aqui na ingestao.
    _run_partition(
        "unidade_fornecimento_completo",
        compras_api.consultar_material_unidade_fornecimento(),
        args.force,
    )


if __name__ == "__main__":
    main()
