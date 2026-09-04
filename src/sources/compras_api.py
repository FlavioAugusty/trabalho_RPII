"""
Cliente para a API de dados abertos do Compras.gov.br
(https://dadosabertos.compras.gov.br) -- cobre, num unico lugar, o que o plano
de trabalho chama de "SIASG" (itens de licitacao + cadastro de UASG) e o
catalogo CATMAT/CATSER.

Endpoints e parametros confirmados ao vivo (nao apenas lidos da spec):

- modulo-uasg/1_consultarUasg          -> statusUasg e OBRIGATORIO (bool).
- modulo-uasg/2_consultarOrgao         -> statusOrgao e OBRIGATORIO (bool).
- modulo-material/1_consultarGrupoMaterial
- modulo-material/2_consultarClasseMaterial
- modulo-material/3_consultarPdmMaterial
- modulo-material/4_consultarItemMaterial
- modulo-material/6_consultarMaterialUnidadeFornecimento
- modulo-contratacoes/2_consultarItensContratacoes_PNCP_14133
    -> dataInclusaoPncpInicial/dataInclusaoPncpFinal sao OBRIGATORIOS
       (formato YYYY-MM-DD), filtram pela data de INCLUSAO do item no PNCP,
       nao pela data de homologacao/resultado.
    -> Filtrar familia CATMAT por `codigoClasse`, NAO por `codigoGrupo`:
       nesse endpoint `codigoGrupo` e um campo de agrupamento de LOTE da
       licitacao (pode vir nulo ou de outra categoria), confirmado com uma
       chamada real (item de fita adesiva/CATMAT classe 7510 veio com
       codigoGrupo=null).
    -> O registro ja traz tanto `valorUnitarioEstimado` quanto
       `valorUnitarioResultado` (preco pago ao fornecedor vencedor) no mesmo
       payload -- nao e preciso combinar com o endpoint 3
       (consultarResultadoItensContratacoes) para obter o alvo do modelo.
       `temResultado=false` quando o item ainda nao foi homologado.

Envelope de paginacao comum a todos os endpoints (confirmado ao vivo):
{"resultado": [...], "totalRegistros": N, "totalPaginas": N, "paginasRestantes": N}
tamanhoPagina aceita entre 10 e 500 (fora disso a API responde texto plano,
nao JSON -- por isso o clamp em _paginate).

Nenhum desses endpoints exige autenticacao.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from config import COMPRAS_API_BASE_URL, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE, MIN_PAGE_SIZE
from src.sources._http import get_json


def _paginate(path: str, params: dict[str, Any], tamanho_pagina: int = DEFAULT_PAGE_SIZE) -> Iterator[dict]:
    """Itera sobre todos os registros de um endpoint paginado do Compras.gov.br."""
    tamanho_pagina = max(MIN_PAGE_SIZE, min(MAX_PAGE_SIZE, tamanho_pagina))
    params = {k: v for k, v in params.items() if v is not None}
    params["tamanhoPagina"] = tamanho_pagina
    pagina = 1
    while True:
        params["pagina"] = pagina
        data = get_json(f"{COMPRAS_API_BASE_URL}{path}", params=params)
        resultado = data.get("resultado") or []
        yield from resultado
        if not resultado or data.get("paginasRestantes", 0) <= 0:
            break
        pagina += 1


def consultar_uasg(status_uasg: bool = True, sigla_uf: str | None = None) -> Iterator[dict]:
    return _paginate("/modulo-uasg/1_consultarUasg", {"statusUasg": status_uasg, "siglaUf": sigla_uf})


def consultar_orgao(status_orgao: bool = True) -> Iterator[dict]:
    return _paginate("/modulo-uasg/2_consultarOrgao", {"statusOrgao": status_orgao})


def consultar_grupo_material(codigo_grupo: int | None = None) -> Iterator[dict]:
    return _paginate("/modulo-material/1_consultarGrupoMaterial", {"codigoGrupo": codigo_grupo})


def consultar_classe_material(codigo_grupo: int | None = None) -> Iterator[dict]:
    return _paginate("/modulo-material/2_consultarClasseMaterial", {"codigoGrupo": codigo_grupo})


def consultar_pdm_material(codigo_grupo: int | None = None, codigo_classe: int | None = None) -> Iterator[dict]:
    return _paginate(
        "/modulo-material/3_consultarPdmMaterial",
        {"codigoGrupo": codigo_grupo, "codigoClasse": codigo_classe},
    )


def consultar_item_material(codigo_classe: int | None = None, codigo_grupo: int | None = None) -> Iterator[dict]:
    return _paginate(
        "/modulo-material/4_consultarItemMaterial",
        {"codigoClasse": codigo_classe, "codigoGrupo": codigo_grupo},
    )


def consultar_material_unidade_fornecimento(codigo_pdm: int | None = None) -> Iterator[dict]:
    return _paginate("/modulo-material/6_consultarMaterialUnidadeFornecimento", {"codigoPdm": codigo_pdm})


def consultar_itens_contratacoes(
    data_inclusao_pncp_inicial: str,
    data_inclusao_pncp_final: str,
    codigo_classe: int | None = None,
    material_ou_servico: str | None = None,
) -> Iterator[dict]:
    """
    Itens de contratacao sob a Lei 14.133/2021 (regime atual). Datas em
    formato 'YYYY-MM-DD'. Cada registro ja traz descricao, unidade de medida,
    quantidade, valorUnitarioEstimado e valorUnitarioResultado.
    """
    return _paginate(
        "/modulo-contratacoes/2_consultarItensContratacoes_PNCP_14133",
        {
            "dataInclusaoPncpInicial": data_inclusao_pncp_inicial,
            "dataInclusaoPncpFinal": data_inclusao_pncp_final,
            "codigoClasse": codigo_classe,
            "materialOuServico": material_ou_servico,
        },
    )
