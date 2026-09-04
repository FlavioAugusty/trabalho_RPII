"""
Uso: python -m scripts.download_ipca [--force]  (a partir da raiz do projeto)

Baixa a serie historica completa do IPCA (BCB, SGS 433). Usada por
src/deflate.py para deflacionar valor_unitario. Sem paginacao, sem filtro de
categoria -- roda em segundos.
"""
from __future__ import annotations

import argparse

from src.sources.ipca import download_ipca


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebaixar mesmo se ja existir localmente")
    args = parser.parse_args()

    path = download_ipca(force=args.force)
    n_linhas = sum(1 for _ in path.open(encoding="utf-8")) - 1
    print(f"IPCA: {path} ({n_linhas} observacoes mensais)")


if __name__ == "__main__":
    main()
