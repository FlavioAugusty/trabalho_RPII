"""
Ingestao da serie historica do IPCA (Banco Central, SGS serie 433 -- variacao
percentual mensal, NAO indice de nivel). Sem autenticacao, sem paginacao: uma
unica chamada devolve a serie completa desde 1980.

Fonte: https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=csv
"""
from __future__ import annotations

from pathlib import Path

from config import BCB_IPCA_URL, RAW_IPCA_DIR
from src.sources._http import get_text

DEST_FILENAME = "serie_completa.csv"


def download_ipca(force: bool = False) -> Path:
    """Baixa (com cache local) a serie completa do IPCA. Retorna o path do CSV salvo."""
    RAW_IPCA_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_IPCA_DIR / DEST_FILENAME
    if dest.exists() and not force:
        return dest

    csv_text = get_text(BCB_IPCA_URL)
    dest.write_text(csv_text, encoding="utf-8")
    return dest


if __name__ == "__main__":
    path = download_ipca()
    n_linhas = sum(1 for _ in path.open(encoding="utf-8")) - 1
    print(f"IPCA salvo em {path} ({n_linhas} observacoes mensais).")
