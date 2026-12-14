# Piloto: editais do PNCP para validar alertas

Amostra: **30 contratações** (de 183 itens implausíveis da triagem), com **38 itens** avaliados, semente 42. Até 4 documentos por compra, mais relevantes primeiro (edital, termo de referência...). Tempo total: 1 min.

O edital é anterior à disputa: traz o valor **estimado**, não o preço pago. Por isso um item só conta como localizado quando a descrição e o valor estimado (unitário ou total) aparecem juntos no texto.

As regras de localização são heurísticas de piloto. Elas medem **onde o caminho automático trava**; não decidem se um item é sobrepreço. A confiabilidade da própria heurística deve ser conferida à mão (última seção).

## Contratações

| Etapa | Contratações | % |
|---|---:|---:|
| Na amostra | 30 | 100% |
| Com documento listado no PNCP | 30 | 100% |
| Com ao menos um documento baixado | 30 | 100% |
| Com ao menos um documento com texto extraível | 30 | 100% |
| Com **todos** os documentos listados lidos | 27 | 90% |

Tipos de documento listados: Edital (15); Outros Documentos (9); Aviso de Contratação Direta (8); Ato que autoriza a Contratação Direta (7); Documento de Formalização da Demanda - DFD (3); Termo de Referência (2); Minuta de Ata de Registro de Preços (1).
Formatos dos documentos baixados: pdf (28); zip (15); doc_xls_antigo (1).
1 compras têm mais documentos do que o limite de 4 por compra; o item pode estar num documento que não foi lido (aumente `--max-docs`).

## Itens

| Situação | Itens | % |
|---|---:|---:|
| Compra sem documento listado no PNCP | 0 | 0% |
| Documentos baixados, sem texto extraível (escaneado ou formato sem leitor) | 0 | 0% |
| Item não localizado (todos os documentos da compra foram lidos) | 9 | 24% |
| Item não localizado, mas há documentos ilegíveis (escaneado, formato antigo ou fora do limite) | 4 | 11% |
| Item localizado, valor estimado não aparece perto | 14 | 37% |
| Item e valor estimado localizados | 11 | 29% |

O valor estimado registrado aparece escrito em algum documento lido para **28 de 38** itens (74%), independentemente de a descrição ter sido localizada.

Entre os 25 itens cuja descrição foi localizada, a distância até o valor estimado é: até 900 caracteres em 11; de 900 a 20.000 em 6; acima de 20.000 em 1; valor ausente do documento do item em 7. Distância grande indica descrição e valores em tabelas separadas (o que pede leitura de tabelas, não só de texto corrido); valor ausente pode ser orçamento sigiloso ou arredondamento diferente.

## Falhas mais comuns

- pdf sem texto (provavel escaneado) (2x)
- ValueError: formato sem leitor: doc_xls_antigo (1x)

## Para conferir à mão

**Atenção:** a conferência feita ao desenvolver o piloto achou um falso positivo. O valor estimado encontrado perto da descrição era o *Total Global* de uma tabela com vários itens (compra `59952259000185-1-000091/2025`), não o valor do item da triagem. Item e valor localizados é, portanto, um **indício**, não uma confirmação.

Abra o link e veja se o trecho é mesmo o item da triagem e se o valor estimado do edital bate com o registrado. Anote em `veredicto_manual` no CSV de itens. Com 10 a 15 conferências já dá para estimar quanto a heurística acerta.

### Classificados como item e valor estimado localizados

- [76958974000144-1-000061/2025](https://pncp.gov.br/app/editais/76958974000144/2025/61) | FITA | estimado registrado R$ 23222.90 | pontuação 1.0
  - trecho: _Fita Descrição Detalhada: Fita Tipo: Tyvek, Material: Polietileno, Cor: Branca, Comprimento: 45,72M, Largura: 2,5CM, Aplicação: Restauração Livros_
- [06296024000116-1-000014/2025](https://pncp.gov.br/app/editais/06296024000116/2025/14) | PERFURADOR PAPEL | estimado registrado R$ 123082.32 | pontuação 1.0
  - trecho: _Perfurador Papel Descrição Detalhada: Perfurador Papel Material: Metal, Tipo: Mesa, Capacidade Perfuração: 22FL, Funcionamento: Manual, Quantidade Furos_
- [00394452000103-1-005976/2026](https://pncp.gov.br/app/editais/00394452000103/2026/5976) | PERFURADORA PAPEL PARA ESPIRAL | estimado registrado R$ 46713.05 | pontuação 1.0
  - trecho: _Mínimo entre Lances (R$): 0,01 Local de Entrega (Quantidade): BRASÍLIA/DF (1) 6 - Perfuradora papel para espiral Descrição Detalhada: Perfuradora Papel Para Espiral Material: Aço, Funcionamento: Manua_
- [07911696000157-1-000145/2025](https://pncp.gov.br/app/editais/07911696000157/2025/145) | FITA ADESIVA | estimado registrado R$ 78094.17 | pontuação 1.0
  - trecho: _Fita Adesiva Descrição Detalhada: Fita Adesiva Material: Papel Crepado, Tipo: Fita Adesiva Autoclave, Largura: 19MM, Comprimento: 30M, Aplicação: Esterilização, Características Adicionais: Com Camada _
- [59952259000185-1-000091/2025](https://pncp.gov.br/app/editais/59952259000185/2025/91) | CARIMBO | estimado registrado R$ 26070.00 | pontuação 0.6
  - trecho: _Carimbo automático retangular – 49 x 68 mm; 299301 R$ 150,00 R$ 750,00 17 até 05 Carimbo automático numerador retangular (c/base p/texto nas partes de cima e de baixo) – 8 fitas – 30 x 58 mm; 299301 R_
- [18677591000100-1-000428/2025](https://pncp.gov.br/app/editais/18677591000100/2025/428) | CARIMBO | estimado registrado R$ 23637.50 | pontuação 1.0
  - trecho: _Carimbo Descrição Detalhada: Carimbo Material Corpo: Acrílico, Material Base: Resina, Comprimento: 3,50CM, Largura: 1,10CM, Tipo: Automático, Formato: Retangular_

### Texto lido, mas item não localizado (possíveis falhas da heurística)

- [28305936000140-1-000067/2026](https://pncp.gov.br/app/editais/28305936000140/2026/67) | BASE PARA CARIMBO | estimado registrado R$ 21788.52 | pontuação 0.5
  - trecho: _Base para carimbo_
- [13927801000653-1-000037/2025](https://pncp.gov.br/app/editais/13927801000653/2025/37) | IMPRESSO PADRONIZADO | estimado registrado R$ 907217.44 | pontuação 0.0
- [34869354000199-1-000064/2025](https://pncp.gov.br/app/editais/34869354000199/2025/64) | BLOCO RECIBO PAGAMENTO | estimado registrado R$ 88947.93 | pontuação 0.5
  - trecho: _recibo vinculado ao serviço prestado. Os fatos revelam que a apresentação da despesa, será processada por meios extraordinários, por circunstâncias alheias à vontade da Administração, afigurando-se, a_
- [37115433000100-1-000025/2025](https://pncp.gov.br/app/editais/37115433000100/2025/25) | IMPRESSO PADRONIZADO | estimado registrado R$ 11528.00 | pontuação 0.22
  - trecho: _ÓRGÃO: CONSELHO REGIONAL DE PSICOLOGIA DA 6ª REGIÃO - CRP-06 Unidade Requisitante: Comunicação Responsável Pela Demanda: Edson Ferreira Dias Júnior E-mail: edson.dias@crpsp.org.br Telefone: +55 11 947_
- [33583550000130-1-000095/2025](https://pncp.gov.br/app/editais/33583550000130/2025/95) | CARIMBO | estimado registrado R$ 14800.00 | pontuação 0.2
  - trecho: _Carimbo Comemorativo, voltados para celebração, registro e perpetuação dos eventos institucionais. Desejosos de fazer parte das comemorações, apresentamos esta Proposta Comercial como solução em comun_
- [08024822000114-1-000022/2025](https://pncp.gov.br/app/editais/08024822000114/2025/22) | CANETA ESFEROGRÁFICA | estimado registrado R$ 11319.13 | pontuação 0.58
  - trecho: _CANETA ESFEROGRÁFICA COR AZUL PONTA FINA – MATERIAL ACRILICO TRANSPARENTE_
