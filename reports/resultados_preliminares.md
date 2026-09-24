# Resultados Preliminares — Análise Exploratória dos Dados

Material de apoio para a seção "Resultados preliminares" da entrega (limite de
3 páginas). Todos os números vêm de `reports/eda.json`, gerado por
`scripts/run_eda.py` sobre os dados efetivamente baixados.

---

## 1. Volume e cobertura da base

Ingestão do endpoint de itens de contratação do Compras.gov.br, grupo CATMAT 75
(material de escritório), 12 meses de publicação encerrados em 04/2026.

| Indicador | Valor |
|---|---|
| Itens brutos coletados | 104.387 |
| Partições mensais (4 classes × 12 meses) | 48 |
| Com resultado homologado | 85.279 (81,7%) |
| Com orçamento sigiloso | 13.914 (13,3%) |
| Famílias CATMAT (PDM) distintas | 261 |

Distribuição por classe: 7510 *Artigos de escritório* 73.911 (70,8%);
7520 *Acessórios de mesa* 17.837 (17,1%); 7540 *Formulários* 12.138 (11,6%);
7530 *Artigos de marcação* 501 (0,5%).

Retenção ao longo do pipeline:

| Etapa | Itens | % do bruto |
|---|---|---|
| Brutos | 104.387 | 100,0% |
| Após normalização de unidade e deflação | 85.412 | 81,8% |
| Dentro da janela temporal de modelagem | 79.020 | 75,7% |
| → treino / validação / teste | 63.370 / 10.080 / 5.570 | 80,2% / 12,8% / 7,0% |

A perda de 18,2% na primeira etapa corresponde a itens sem resultado homologado
(sem preço a modelar). A perda adicional de 6,1% são 6.383 itens cuja
homologação ocorreu após 04/2026 — censura à direita, discutida na Seção 7.

---

## 2. Heterogeneidade das descrições

Esta é a premissa central do trabalho e precisa ser qualificada com cuidado,
porque o dado real é mais estruturado do que a formulação inicial sugere.

Há **15.136 descrições distintas** para 79.020 itens. Ou seja, cada texto se
repete em média 5,2 vezes: as descrições **não** são totalmente livres, pois
seguem o padrão descritivo do CATMAT.

A heterogeneidade, porém, é inegável **dentro de cada família**:

| Família (PDM) | Itens | Descrições distintas |
|---|---|---|
| FITA ADESIVA | 6.583 | 1.214 |
| PASTA ARQUIVO | 5.491 | 1.470 |
| CANETA ESFEROGRÁFICA | 3.862 | 532 |
| IMPRESSO PADRONIZADO | 3.476 | 729 |
| ENVELOPE | 3.054 | 514 |
| CLIPE | 2.902 | 301 |
| ETIQUETA ADESIVA | 1.502 | 648 |

Um único produto canônico — caneta esferográfica — aparece sob **532 redações
diferentes**. A variação predominante é de pontuação e formatação, não de
vocabulário. Exemplo real de par do mesmo produto com preços distintos:

```
A: PINCEL ATÔMICO, MATERIAL PLÁSTICO RECICLADO, TIPO PONTA FELTRO, ...
   → R$ 2,57
B: PINCEL ATÔMICO, MATERIAL: PLÁSTICO RECICLADO , TIPO PONTA: FELTRO , ...
   → R$ 5,00
```

A diferença textual entre A e B são dois-pontos e espaços; a diferença de preço
é de 95%. **É esse o problema que o trabalho ataca.**

> Ajuste sugerido à Introdução: a afirmação de que "um mesmo produto aparece
> descrito de dezenas de maneiras diferentes" está correta, mas a causa
> dominante nesta base é ruído de **formatação** sobre um template semi-padronizado,
> e não sinonímia comercial livre. Essa precisão fortalece o argumento, porque
> explica por que n-gramas de caractere superaram *embeddings* semânticos
> (Seção 6).

---

## 3. Efeito da sanitização léxica

Normalização de caracteres, tokenização, correção ortográfica por distância de
Levenshtein (≤2, contra vocabulário do próprio corpus) e lematização com spaCy
`pt_core_news_sm`.

| Indicador | Valor |
|---|---|
| Vocabulário bruto | 11.530 termos |
| Vocabulário após sanitização | 4.176 termos |
| **Redução** | **63,8%** |
| Tokens por item (antes → depois) | 20,3 → 19,5 |

A redução de vocabulário (63,8%) é uma ordem de magnitude maior que a redução de
tokens (4,1%): a sanitização colapsa variantes grafadas de um mesmo termo, sem
descartar conteúdo. É o comportamento desejado.

Cobertura da extração de entidades sobre os 104.387 itens: substantivo canônico
em 100,0%, ao menos um atributo técnico em **94,4%**. Por atributo:
material 73,9%, tipo 72,2%, cor 28,7%, acondicionamento 21,1%, gramatura 19,2%,
dimensões 8,9%, formato 4,4%, capacidade 2,0%, número 1,2%.

A cobertura de `material` era 49,2% e a de `formato` 2,3% antes de uma correção
necessária: os padrões de extração são escritos sem acento (`plastico`,
`oficio`), mas as descrições vêm acentuadas, de modo que "MATERIAL PLÁSTICO" não
era reconhecido. Passou-se a remover os acentos antes da aplicação dos padrões, e
a aceitar formas adjetivas flexionadas ("RÉGUA PLÁSTICA").

---

## 4. Normalização da unidade de fornecimento

Etapa que o plano classifica como crítica, e o dado confirma.

**Achado principal:** o campo `unidadeMedida` da API **embute o multiplicador**
em rótulos como `"Caixa 12,00 UN"`, `"Bloco 100,00 FL"`, `"Rolo 50,00 M"`.
São 508 rótulos distintos, e 28,6% dos itens brutos contêm quantidade embutida.
Sem interpretá-la, compara-se o preço de uma caixa de 12 canetas com o preço de
uma caneta.

| Fonte da resolução da unidade | Itens | % |
|---|---|---|
| Rótulo estruturado da API (`api_label`) | 25.193 | 29,5% |
| Identidade (rótulo simples já canônico) | 59.804 | 70,0% |
| Texto livre da descrição | 268 | 0,3% |
| Não convertida | 147 | 0,2% |

Efeito nos 25.196 itens (29,5%) que receberam multiplicador:

| Indicador | Valor |
|---|---|
| Fator de conversão mediano | 50,0× |
| Preço mediano observado | R$ 10,0000 |
| Preço mediano normalizado | R$ 0,2376 |

Unidades canônicas resultantes: UNIDADE 90,4%, FOLHA 4,8%, METRO 2,5%,
GRAMA 0,8%, MILILITRO 0,6%.

Dois artefatos do dado real que exigiram tratamento explícito: os rótulos
`"Unidade"` e `"Unidade  "` (com espaços à direita) somam 69,6% da base e eram
tratados como unidades distintas; e o rótulo `"UNIDADE 0,00 "` (535 itens) traz
quantidade zero, que não é multiplicador válido.

---

## 5. Distribuição do preço e qualidade do dado

Preço unitário normalizado e deflacionado (IPCA/BCB série 433, encadeado,
base 04/2026):

| Quantil | Valor |
|---|---|
| P1 | R$ 0,0013 |
| P5 | R$ 0,0279 |
| P25 | R$ 0,5147 |
| **P50** | **R$ 2,2793** |
| P75 | R$ 9,7750 |
| P95 | R$ 59,3953 |
| P99 | R$ 324,9722 |
| Máximo | R$ 699.024.505,18 |

A média (R$ 9.199,01) é quatro mil vezes a mediana — a distribuição é dominada
por valores extremos, o que justifica modelar `log(1+preço)` e usar métricas
robustas.

**Erros de lançamento.** Os extremos não são sobrepreço, são erro de cadastro.
Os cinco maiores preços unitários têm todos quantidade contratada igual a 1, o
que indica valor total lançado no campo de valor unitário:

| Preço unitário | Família | 
|---|---|
| R$ 699.024.505,18 | IMPRESSO PADRONIZADO |
| R$ 4.868.847,81 | PASTA ARQUIVO |
| R$ 2.992.443,00 | ESTOJO |
| R$ 2.422.842,84 | RÉGUA ESCRITÓRIO |
| R$ 2.393.536,18 | CADERNO |

Incidência de valores implausíveis para material de escritório:

| Faixa | Itens | % |
|---|---|---|
| Acima de R$ 1.000.000/unidade | 6 | 0,01% |
| Acima de R$ 100.000/unidade | 30 | 0,04% |
| Acima de R$ 10.000/unidade | 135 | 0,17% |
| Acima de R$ 1.000/unidade | 409 | 0,52% |
| Abaixo de R$ 0,01/unidade | 1.970 | 2,49% |

**Implicação operacional:** o item de maior razão observado/predito em todo o
teste é um clipe de papel a R$ 1.980.440,66 por unidade. Sem filtro de
plausibilidade prévio, o topo da lista de alertas é ocupado por erros de
digitação e o gestor não encontra casos reais de sobrepreço entre os primeiros.

---

## 6. O preço estimado funciona como teto vinculante

Achado não previsto no plano, com consequência direta para a tese.

Razão entre preço de resultado e preço estimado (n = 85.042):

| Quantil | Razão |
|---|---|
| P1 | 0,087 |
| P25 | 0,439 |
| **P50** | **0,665** |
| P75 | 0,919 |
| P95 | 1,000 |
| P99 | 1,000 |

Apenas **151 itens (0,18%)** fecham acima do valor estimado, e os quantis de P90
a P99 saturam exatamente em 1,000. O desconto mediano obtido no certame é de
**33,5%**.

**Leitura:** a estimativa oficial opera como preço máximo aceitável, e o certame
sistematicamente obtém desconto sobre ela. Logo, se há sobrepreço, ele está
embutido na **estimativa elaborada na fase de planejamento**, não na disputa.

Isso sustenta diretamente o argumento de deslocar a capacidade analítica para a
fase interna de planejamento — que é justamente a diferenciação proposta frente
ao ALICE e aos sistemas do TCU, que operam sobre o documento já publicado.

Consequência metodológica: `valorUnitarioEstimado` foi **deliberadamente
excluído** dos atributos preditivos. Ele é o teto do próprio valor que se quer
prever; incluí-lo tornaria o modelo circular.

---

## 7. Dispersão dentro da família: por que estimar condicionalmente

Se o preço fosse homogêneo dentro de cada família, bastaria comparar contra a
mediana do grupo e o trabalho seria desnecessário. Não é o caso.

Entre as 211 famílias com ao menos 20 itens (chave = PDM + unidade canônica):

| Indicador da razão P95/P50 intrafamília | Valor |
|---|---|
| Mediana | 7,3× |
| Média | 38,8× |
| Máximo | 2.581× |

Mesmo após padronizar a descrição, converter a unidade e deflacionar o valor, o
percentil 95 de uma família típica é **7,3 vezes** a sua mediana. Parte dessa
dispersão é legítima (quantidade contratada, órgão, região, data), e é
exatamente essa parte que a estimativa condicional isola — a lacuna
metodológica que o trabalho se propõe a preencher.

---

## 8. Estado da avaliação da padronização (F1 / κ de Cohen)

Instrumento construído e pronto; **rotulagem pendente**, por ser manual e
independente, conforme o método exige.

- Arquivo: `data/processed/pares_padronizacao.csv` — **500 pares**
- Amostragem estratificada por similaridade de cosseno (TF-IDF char 3-5), 100
  pares em cada faixa: [0,90–1,00], [0,75–0,90), [0,60–0,75), [0,45–0,60),
  [0,00–0,45). Pares aleatórios seriam ~100% negativos e não mediriam nada.
- O sistema prediz "mesmo produto" em 274 pares (54,8%).
- Colunas `rotulo_anotador_1` e `rotulo_anotador_2` estão **vazias**, para
  preenchimento independente pela dupla.
- Avaliação: `python scripts/evaluate_pair_sample.py` calcula κ de Cohen entre
  anotadores e, contra o rótulo consolidado, precisão/revocação/F1 globais e por
  faixa de similaridade.

Os rótulos não foram gerados automaticamente de forma deliberada: o κ de Cohen
mede concordância entre dois anotadores humanos e perderia qualquer sentido se
preenchido por regra.

---

## 9. Síntese dos resultados de modelagem

Detalhamento completo em `reports/model_comparison.md`.

| Modelo | MAE val | RMSE val | Ganho de MAE vs. mediana CATMAT |
|---|---|---|---|
| `baseline_iqr` (P75+1,5·IQR por família) | **0,5633** | 0,9689 | 42,2% |
| `xgb_tfidf_mae` | 0,5760 | 0,9752 | **40,9%** |
| `xgb_tfidf` | 0,6247 | **0,9272** | 35,9% |
| `baseline_catmat` (mediana por CATMAT) | 0,9746 | 1,3214 | — |

Três conclusões:

1. **Contra a prática corrente o ganho é grande:** 40,9% de redução de MAE.
2. **A regra estatística por família não foi superada em MAE** (0,5633 vs.
   0,5760), embora tenha sido em RMSE (0,9272 vs. 0,9689, 4,3% melhor). A
   mediana é o preditor ótimo em erro absoluto, o que lhe dá vantagem estrutural
   nessa métrica; treinar o XGBoost com perda L1 reduz a distância de 10,9% para
   2,3%, sem revertê-la.
3. **A granularidade do agrupamento importa mais que o modelo:** trocar a chave
   de classe CATMAT (4 valores) por PDM (261 valores) reduz o MAE de 0,9746 para
   0,5633 usando a mesma estatística — mediana de grupo.

O item 2 exige correção na redação do objetivo específico correspondente, e o
item 3 é um resultado positivo que não estava previsto e merece destaque próprio
na Discussão.
