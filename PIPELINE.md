# Pipeline de Ingestão — Detecção de Sobrepreço em Compras Públicas

Este documento descreve **como a camada de ingestão foi de fato implementada**,
com referência cruzada às seções do plano de trabalho acadêmico (RP_II) onde
relevante. Cobre só a etapa 1 do pipeline (`data/raw/`) — sanitização,
extração de entidades, normalização de unidade e vetorização (Fases 1-4 do
plano acadêmico, Seção 4.3) ainda não foram implementadas.

## 1. Visão geral

```
IPCA (BCB)              → src/sources/ipca.py         → data/raw/ipca/
UASG/CATMAT/CATSER       → src/sources/compras_api.py  → data/raw/compras_catalogo/
Itens de contratação     → src/sources/compras_api.py  → data/raw/compras_itens_contratacao/
Atas/contratos/PCA (PNCP, reservado, não usado ainda) → src/sources/pncp.py
```

Todos os clientes usam o mesmo esqueleto de retry/paginação
(`src/sources/_http.py`) e escrevem partições JSONL(.gz) idempotentes via
`src/jsonl_store.py` — uma partição só é considerada "baixada" quando seu
marcador `<arquivo>.done` existe, escrito somente após todas as páginas
daquela partição terminarem com sucesso.

## 2. Fonte real do que o plano acadêmico chama de "SIASG" e "PNCP"

Investigação ao vivo (chamadas reais, não apenas leitura de documentação)
mostrou que a API `dadosabertos.compras.gov.br` cobre, num único lugar, tudo
que o plano de trabalho descreve como vindo de "SIASG" (itens de licitação +
cadastro de UASG) e do catálogo "CATMAT/CATSER": módulos `modulo-uasg`,
`modulo-material`, `modulo-servico` e `modulo-contratacoes` (este último sob o
regime da Lei 14.133/2021). A API nativa do PNCP (`pncp.gov.br/api/consulta`)
fica reservada para o que essa unificada não espelha (atas, contratos, PCA).

Nenhuma das 3 fontes exige autenticação — confirmado com chamadas reais sem
qualquer header de auth.

## 3. Achado crítico: `codigoClasse` vs `codigoGrupo`

No endpoint `modulo-contratacoes/2_consultarItensContratacoes_PNCP_14133`, o
campo `codigoGrupo` do registro retornado **não é a família CATMAT** — é um
campo de agrupamento de lote da licitação (pode vir `null` mesmo para um item
com `codigoClasse` de CATMAT válido, confirmado com um item real de fita
adesiva/classe 7510 que veio com `codigoGrupo: null`). O filtro correto de
categoria é por `codigoClasse`. Isso teria sido um bug silencioso — itens
filtrados incorretamente ou faltando — se codado direto de um resumo da
documentação sem testar contra um payload real.

## 4. `valor_unitario`: um único endpoint já traz tudo

Confirmado com uma chamada real: o mesmo registro de
`consultarItensContratacoes_PNCP_14133` já contém `descricaodetalhada`,
`unidadeMedida`, `quantidade`, `codItemCatalogo`, `codigoPdm`,
`unidadeOrgaoCodigoUnidade`, `orgaoEntidadeCnpj`, **e** tanto
`valorUnitarioEstimado` quanto `valorUnitarioResultado`. Não é preciso
combinar com o endpoint `3_consultarResultadoItensContratacoes_PNCP_14133`
para obter o preço pago ao fornecedor vencedor.

**Alvo do modelo**: `valorUnitarioResultado` (preço efetivamente pago),
confirmado com o usuário. `valorUnitarioEstimado` é salvo junto no raw (sem
custo extra de chamada) para QA/comparação futura, mas não é o alvo.

O filtro de janela temporal do endpoint 2 é sobre `dataInclusaoPncpInicial`/
`dataInclusaoPncpFinal` — **data de inclusão do item no PNCP**, não data de
homologação. Um item incluído no fim da janela pode ainda não ter resultado
(`temResultado: false`, `valorUnitarioResultado: null`) — normal e esperado;
o filtro por resultado homologado fica para a fase de construção de features,
não para a ingestão.

## 5. Risco em aberto: `num_participantes`

A Tabela 1 do plano acadêmico lista `num_participantes` (proxy de
competitividade) como atributo do modelo. Nenhum dos endpoints testados
(`consultarItensContratacoes_PNCP_14133` nem
`consultarResultadoItensContratacoes_PNCP_14133`) expõe contagem de
propostas/participantes — só o fornecedor vencedor. **Este é um gap real de
dados, não um detalhe de implementação.** Fica registrado aqui para decisão
com o orientador: possíveis caminhos são (a) derivar um proxy a partir de
outro endpoint ainda não investigado, (b) tratar como atributo ausente com
imputação explícita, ou (c) remover do escopo da Tabela 1. Nenhuma dessas
opções foi implementada — não vamos inventar um proxy sem validação.

## 6a. Nota de execução: unidade de fornecimento é catálogo completo, não por-PDM

A primeira tentativa de baixar `modulo-material/6_consultarMaterialUnidadeFornecimento`
chamava o endpoint uma vez por `codigoPdm` (centenas de chamadas sequenciais
encadeadas) — travou no meio por uma falha transitória de rede
(`NameResolutionError`), sem ter escrito nenhum `.done` (a escrita só
acontecia depois do laço inteiro terminar). Investigando, o endpoint sem
filtro `codigoPdm` devolve o catálogo completo (~38 mil registros, ~77
páginas de 500) num único sweep paginado — trocado para isso: menos chamadas,
mais robusto a falhas transitórias, e o filtro para os PDMs relevantes ao
material de escritório fica para a fase de normalização de unidade
(`src/units.py`, por join local), não para a ingestão.

## 5b. Achado crítico: o relógio do sistema estava dessincronizado do mundo real

Durante a execução, `janela_12_meses_fechados()` (ancorada em
`datetime.date.today()`, que este ambiente reportava como 09/2026) gerou uma
janela cujos 4 últimos meses (05/2026-08/2026) vieram **zerados** para as 4
classes. Investigado ao vivo: consultando `dataInclusaoPncpInicial=2026-04-01`
a `dataInclusaoPncpFinal=2026-09-02`, o total de registros bateu exatamente
com o de abril isolado — ou seja, a API pública (dado real, não um cache
nosso) simplesmente não tem NENHUM registro com `dataInclusaoPncp` depois de
meados de abril/2026. O relógio do sistema deste ambiente estava adiantado
em relação ao mundo real em vários meses.

Correção: `janela_12_meses_fechados()` passou a aceitar um `ultimo_mes`
explícito (em vez de depender só do relógio do sistema), e
`download_compras_itens.py` ganhou a flag `--ate YYYY-MM`. Os 4 meses vazios
(05-08/2026) foram apagados (não eram dado real, eram "meses do futuro" que
o relógio local achava que já tinham passado) e a janela foi reancorada em
`--ate 2026-04`, back-preenchendo 05-08/2025 para fechar 12 meses reais
(05/2025-04/2026). Isso é um problema do ambiente de execução, não da fonte
de dados nem do pipeline — vale investigar/reportar separadamente se este
comportamento persistir em sessões futuras.

## 6. Escopo do primeiro pull (confirmado com o usuário) — resultado final

- Categoria: CATMAT grupo 75 ("material de escritório"), classes 7510, 7520,
  7530, 7540 (`config.CATMAT_CLASSES_MATERIAL_ESCRITORIO`).
- Janela: 12 meses fechados reais, 05/2025-04/2026 (ver 5b acima).
- **Volume real baixado: 104.387 itens**, em 48 partições
  (4 classes × 12 meses), todas com marcador `.done`.
  - Com resultado homologado (`valorUnitarioResultado` preenchido): 85.279
    (81,7%).
  - Sem resultado ainda (`temResultado=false`): 19.108 (18,3%) — itens
    incluídos no PNCP mas ainda não homologados na data de corte da consulta;
    esperado, não é erro de ingestão (ver Seção 4).

## 7. Scripts de ingestão

| Script | O que baixa | Particionamento |
|---|---|---|
| `scripts/download_ipca.py` | Série completa do IPCA | 1 arquivo único |
| `scripts/download_compras_catalogo.py` | UASG, órgãos, CATMAT (grupo/classe/pdm/item) + unidade de fornecimento oficial | 1 arquivo por recorte (carga cadastral, não temporal) |
| `scripts/download_compras_itens.py` | Itens de contratação (o dataset principal de treino) | 1 arquivo por (classe, mês) |

Todos aceitam `--force` para rebaixar ignorando o cache local.
`download_compras_itens.py` aceita `--meses N` para ajustar o tamanho da
janela e `--ate YYYY-MM` para ancorar o último mês fechado manualmente (ver
Seção 5b — necessário enquanto o relógio do sistema não estiver confiável).

## 8. Estado atual do projeto

- **Implementado, executado e verificado**: ingestão das 3 fontes para o
  escopo do item 6. Verificações feitas: contagem de partições (48/48 com
  `.done`), amostra de registro com todos os campos esperados presentes,
  cobertura de `valorUnitarioResultado` medida (81,7%), e idempotência
  confirmada (reexecução completa após o backfill: 48/48 partições puladas,
  nenhuma chamada de rede repetida).
- **Não implementado ainda**: sanitização léxica, extração de entidades,
  normalização de unidade, deflacionamento, vetorização, modelagem, alerta,
  SHAP (Fases 1-4 do plano acadêmico, Seção 4.3-4.4) — próximas quinzenas.
- **`src/sources/pncp.py`**: implementado, mas só
  `consultar_contratacoes_por_publicacao` foi validado contra um payload
  real. `consultar_atas` e `consultar_contratos` usam paths/parâmetros lidos
  de documentação de terceiros, não confirmados — validar antes de depender
  deles.
- **ICPSet (benchmark externo, Seção 4.1 do plano acadêmico)**: não
  baixado — é um dataset acadêmico de terceiros sem link de download
  automatizável identificado; requer obtenção manual pelo usuário.
- **Relógio do sistema**: ver Seção 5b — se isto persistir em sessões
  futuras, janelas temporais "automáticas" (sem `--ate` explícito) vão
  continuar gerando meses vazios silenciosamente até serem investigadas.
