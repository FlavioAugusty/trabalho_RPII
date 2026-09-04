"""
Cliente para a API de consulta nativa do PNCP (https://pncp.gov.br/api/consulta),
publica e sem autenticacao. Reservado para o que o Compras.gov.br NAO espelha:
atas de registro de preco, contratos, PCA. Nao usado na primeira ingestao
(que usa src.sources.compras_api para os itens de contratacao), mas pronto
para as proximas quinzenas.

ATENCAO: formato de data e 'yyyyMMdd' (ex. '20250801'), DIFERENTE do formato
'YYYY-MM-DD' usado por src.sources.compras_api -- erro facil de cometer ao
reusar codigo entre os dois clientes.

`codigoModalidadeContratacao` e obrigatorio em varios endpoints (confirmado:
uma chamada sem esse parametro retornou HTTP 500). Nao ha uma spec publica
100% verificada aqui ainda -- os paths abaixo vieram de documentacao de
terceiros (gist da comunidade, Postman) e do Swagger oficial, mas so
`consultar_contratacoes_por_publicacao` foi de fato testado com sucesso
durante o desenho deste projeto. Validar contra um payload real antes de
depender de qualquer outra funcao aqui.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from config import PNCP_API_BASE_URL
from src.sources._http import get_json


def _paginate(path: str, params: dict[str, Any], resultado_key: str = "data") -> Iterator[dict]:
    params = {k: v for k, v in params.items() if v is not None}
    pagina = 1
    while True:
        params["pagina"] = pagina
        data = get_json(f"{PNCP_API_BASE_URL}{path}", params=params)
        resultado = data.get(resultado_key) or []
        yield from resultado
        total_paginas = data.get("totalPaginas", 1)
        if not resultado or pagina >= total_paginas:
            break
        pagina += 1


def consultar_contratacoes_por_publicacao(
    data_inicial: str,
    data_final: str,
    codigo_modalidade_contratacao: int,
    codigo_municipio_ibge: str | None = None,
    uf: str | None = None,
    cnpj: str | None = None,
) -> Iterator[dict]:
    """Datas em 'yyyyMMdd'. Testado ao vivo com sucesso durante o desenho do projeto."""
    return _paginate(
        "/v1/contratacoes/publicacao",
        {
            "dataInicial": data_inicial,
            "dataFinal": data_final,
            "codigoModalidadeContratacao": codigo_modalidade_contratacao,
            "codigoMunicipioIbge": codigo_municipio_ibge,
            "uf": uf,
            "cnpj": cnpj,
        },
    )


def consultar_atas(data_inicial: str, data_final: str, cnpj: str | None = None) -> Iterator[dict]:
    """NAO VALIDADO contra payload real -- confirmar path/params antes de usar em producao."""
    return _paginate("/v1/atas", {"dataInicial": data_inicial, "dataFinal": data_final, "cnpj": cnpj})


def consultar_contratos(data_inicial: str, data_final: str, cnpj_orgao: str | None = None) -> Iterator[dict]:
    """NAO VALIDADO contra payload real -- confirmar path/params antes de usar em producao."""
    return _paginate("/v1/contratos", {"dataInicial": data_inicial, "dataFinal": data_final, "cnpjOrgao": cnpj_orgao})
