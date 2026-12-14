"""
Configuracao central do projeto: paths, janela temporal e escopo CATMAT do
primeiro pull de dados (material de escritorio). Nada de "magic strings"
espalhadas pelos scripts de ingestao -- tudo referenciado daqui.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_IPCA_DIR = RAW_DIR / "ipca"
RAW_CATALOGO_DIR = RAW_DIR / "compras_catalogo"
RAW_ITENS_DIR = RAW_DIR / "compras_itens_contratacao"
RAW_ICPSET_DIR = RAW_DIR / "icpset"
RAW_PNCP_DOCS_DIR = RAW_DIR / "pncp_documentos"

# --- Compras.gov.br (dadosabertos) -----------------------------------------
COMPRAS_API_BASE_URL = "https://dadosabertos.compras.gov.br"

# CATMAT grupo 75 = "UTENSILIOS DE ESCRITORIO E MATERIAL DE EXPEDIENTE".
# Filtrar por codigoClasse (nao codigoGrupo -- no endpoint de itens de
# contratacao, codigoGrupo e um campo de agrupamento de LOTE da licitacao,
# nao a familia CATMAT; confirmado com uma chamada real).
CATMAT_CLASSES_MATERIAL_ESCRITORIO = [7510, 7520, 7530, 7540]

# --- PNCP (api de consulta nativa) ------------------------------------------
PNCP_API_BASE_URL = "https://pncp.gov.br/api/consulta"

# --- PNCP (api de integracao: documentos anexos das contratacoes) -----------
# E outra api, distinta da de consulta acima. Lista os arquivos (edital, termo
# de referencia...) de uma contratacao em
#   GET {base}/v1/orgaos/{cnpj}/compras/{ano}/{sequencial}/arquivos
# e cada item da lista traz a `url` para baixar o arquivo. Sem autenticacao;
# confirmado ao vivo (manual de integracao do PNCP, secao 11.8).
PNCP_DOCS_API_BASE_URL = "https://pncp.gov.br/api/pncp"

# --- Banco Central (SGS) -----------------------------------------------------
BCB_IPCA_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=csv"


def janela_12_meses_fechados(
    hoje: dt.date | None = None, ultimo_mes: tuple[int, int] | None = None
) -> list[tuple[int, int]]:
    """Lista de (ano, mes) dos 12 meses fechados terminando em `ultimo_mes` (inclusive).

    Por padrao, `ultimo_mes` e o mes anterior ao relogio do sistema (`hoje`).
    Aceitar `ultimo_mes` explicito existe porque o relogio do sistema deste
    ambiente ficou dessincronizado do mundo real durante o desenvolvimento
    (o sistema reportava 09/2026 mas as APIs publicas so tinham dados reais
    ate 04/2026) -- sem esse parametro, a janela "automatica" incluiria meses
    que ainda nao aconteceram de verdade, sempre vazios.
    """
    if ultimo_mes is None:
        hoje = hoje or dt.date.today()
        ano, mes = hoje.year, hoje.month
        mes -= 1
        if mes == 0:
            mes, ano = 12, ano - 1
        ultimo_mes = (ano, mes)

    ano, mes = ultimo_mes
    meses = [ultimo_mes]
    for _ in range(11):
        mes -= 1
        if mes == 0:
            mes, ano = 12, ano - 1
        meses.append((ano, mes))
    return list(reversed(meses))


# HTTP
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_PAGE_SIZE = 500
MIN_PAGE_SIZE = 10   # abaixo disso a API responde texto simples de erro, nao JSON (confirmado ao vivo)
MAX_PAGE_SIZE = 500  # acima disso, mesmo comportamento (confirmado ao vivo)
MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 2.0
REQUEST_SLEEP_SECONDS = 0.3  # nenhuma API expoe rate-limit documentado; ser bom cidadao
