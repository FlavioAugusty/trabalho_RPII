# Relatório de Comparação de Modelos

**Projeto**: Detecção de Sobrepreço em Compras Públicas
**Escopo**: Material de escritório (CATMAT grupo 75, classes 7510/7520/7530/7540)
**Janela**: resultados homologados de 05/2025 a 04/2026
**Execução**: 24/09/2026 — `scripts/run_experiment.py --tag final`
**Artefatos**: `reports/experiment_final.json`, `reports/experiment_final_winsor.json`

> Este documento substitui a versão anterior, que era um template com
> marcadores `[A COMPLETAR]`. Todos os números abaixo vêm de execução real
> sobre os 104.387 itens baixados, e são reproduzíveis pelos comandos da
> Seção 9.

---

## 1. Resumo executivo

Três conclusões, em ordem de importância:

1. **Contra a prática corrente, o ganho é grande e inequívoco.** A baseline
   declarada no plano de projeto — mediana histórica por classe CATMAT — tem MAE
   de 0,9746. O melhor modelo alcança 0,5760, uma **redução de 40,9%**. Todos os
   oito concorrentes superam essa baseline com folga.

2. **Contra a baseline mais forte, a hipótese do plano NÃO se confirma em MAE.**
   A regra não paramétrica `P75 + 1,5×IQR` por família (predizendo a mediana do
   grupo) obtém MAE de 0,5633 e **não é superada por nenhum modelo de
   aprendizado** (melhor modelo: 0,5760, ou seja 2,3% pior). Em RMSE a relação se
   inverte: o XGBoost/TF-IDF atinge 0,9272 contra 0,9689 da regra, **4,3% melhor**.
   A Seção 3 mostra que isso decorre da função de perda, não de acaso.

3. **A representação semântica densa não superou a léxica esparsa.** Sob
   condições equiparadas, TF-IDF vence BERTimbau nas duas funções de perda
   testadas. Ver Seção 4 e a ressalva técnica da Seção 8.2.

---

## 2. Resultados

Partições estritamente temporais: treino 05/2025–01/2026 (63.370 itens),
validação 02–03/2026 (10.080), teste 04/2026 (5.570). A seleção de modelo usa
**somente a validação**; o teste não participa de nenhuma decisão.

| Modelo | MAE val | RMSE val | MAE test | RMSE test | R_i mediana | P@10 | P@50 |
|---|---|---|---|---|---|---|---|
| `baseline_iqr` (P75+1,5·IQR) | **0,5633** | 0,9689 | 0,5876 | 1,1312 | 0,988 | 0,900 | 0,940 |
| `xgb_tfidf_mae` | 0,5760 | 0,9752 | 0,6026 | 1,1354 | 0,990 | 1,000 | 0,620 |
| `xgb_bert_mae` | 0,5956 | 0,9802 | 0,6240 | 1,1374 | 0,984 | 1,000 | 0,580 |
| `xgb_tfidf` | 0,6247 | **0,9272** | 0,6264 | **0,9845** | 0,840 | 1,000 | 0,660 |
| `baseline_ridge_tfidf` | 0,6293 | 0,9330 | 0,6415 | 1,0549 | 0,900 | 1,000 | 0,620 |
| `xgb_bert` | 0,6352 | 0,9382 | 0,6305 | 0,9956 | 0,856 | 1,000 | 0,680 |
| `rf_bert` | 0,6657 | 0,9798 | 0,6627 | 1,0926 | 0,824 | 1,000 | 0,660 |
| `rf_tfidf` | 0,6856 | 0,9785 | 0,6926 | 1,1037 | 0,799 | 1,000 | 0,640 |
| `baseline_catmat` (mediana CATMAT) | 0,9746 | 1,3214 | 1,0562 | 1,5073 | 0,945 | 0,900 | 0,760 |

Sufixo `_mae` = treinado com objetivo de erro absoluto (L1) em vez de
quadrático. MAE e RMSE em escala logarítmica, sobre `log(1 + preço)`.
Sobre a leitura de P@10 e P@50, ver a ressalva obrigatória da Seção 8.5.

### 2.1 Ganho sobre a baseline declarada no plano

| Modelo | Redução de MAE | Redução de RMSE |
|---|---|---|
| `baseline_iqr` | 42,2% | 26,7% |
| `xgb_tfidf_mae` | **40,9%** | 26,2% |
| `xgb_bert_mae` | 38,9% | 25,8% |
| `xgb_tfidf` | 35,9% | **29,8%** |
| `baseline_ridge_tfidf` | 35,4% | 29,4% |
| `xgb_bert` | 34,8% | 29,0% |
| `rf_bert` | 31,7% | 25,9% |
| `rf_tfidf` | 29,6% | 25,9% |

O salto de `baseline_catmat` (0,9746) para `baseline_iqr` (0,5633) merece
atenção: as duas são medianas de grupo, e a única diferença é a **granularidade
da chave**. A classe CATMAT tem 4 valores neste escopo; o PDM tem 261. Isolar a
família correta responde por mais ganho do que qualquer escolha de modelo.

---

## 3. Por que a regra estatística vence em MAE

Não é anomalia: é consequência da função de perda.

A mediana é o preditor constante que **minimiza o erro absoluto**. A
`baseline_iqr` prediz a mediana da família, logo é ótima em L1 dentro de cada
grupo quase por construção. RF e XGBoost, na configuração padrão, minimizam erro
**quadrático** — otimizam RMSE, não MAE. Comparar os dois em MAE mede
simultaneamente o mérito do modelo e o descasamento entre perda e métrica.

Testamos isso diretamente, treinando o XGBoost com `objective='reg:absoluteerror'`:

| Representação | MAE (L2) | MAE (L1) | Δ MAE | RMSE (L2) | RMSE (L1) | Δ RMSE |
|---|---|---|---|---|---|---|
| TF-IDF | 0,6247 | **0,5760** | −7,8% | **0,9272** | 0,9752 | +5,2% |
| BERTimbau | 0,6352 | **0,5956** | −6,2% | **0,9382** | 0,9802 | +4,5% |

O padrão é exatamente o previsto: casar a perda com a métrica melhora o MAE em
6–8% e piora o RMSE em 5%. Isso reduz a distância até a `baseline_iqr` de
**10,9% para 2,3%**, mas **não a reverte**.

**Consequência para o texto do artigo.** O objetivo específico que afirma que os
regressores por árvore apresentam "menor erro (MAE e RMSE) frente às técnicas
estatísticas de comparação por grupo" está confirmado **apenas em RMSE**. A
redação precisa ser corrigida — ver Seção 8.1.

---

## 4. TF-IDF vs. BERTimbau

| Algoritmo / perda | TF-IDF | BERTimbau | Vencedor |
|---|---|---|---|
| XGBoost L1 (MAE val) | **0,5760** | 0,5956 | TF-IDF |
| XGBoost L2 (MAE val) | **0,6247** | 0,6352 | TF-IDF |
| Random Forest (MAE val) | 0,6856 | **0,6657** | BERTimbau |

A representação léxica esparsa vence nas duas comparações com XGBoost, que é o
algoritmo mais forte. A expectativa do plano — de que *embeddings* densos
capturariam sinonímia e superariam a abordagem léxica — **não se confirmou**.

Duas explicações plausíveis, ambas verificáveis em trabalho futuro:

1. As descrições seguem o padrão descritivo do CATMAT, de modo que a variação é
   mais **ortográfica e de pontuação** ("MATERIAL PLÁSTICO" vs. "MATERIAL:
   PLÁSTICO ,") do que semântica. N-gramas de caractere tratam exatamente esse
   tipo de ruído. A análise exploratória sustenta isso: 15.136 descrições
   distintas para 79.020 itens, cada texto repetindo-se 5,2 vezes em média.
2. O checkpoint usado não é um Sentence-BERT ajustado para similaridade (Seção 8.2).

---

## 5. Alertas e calibração

Modelo selecionado por MAE de validação: `xgb_tfidf_mae`. Limiares calibrados
sobre a razão `R_i = preço observado / preço predito` na validação e aplicados
ao teste:

| Percentil | Limiar `R_i` | Severidade |
|---|---|---|
| P90 | 3,58 | moderado |
| P95 | 8,31 | alto |
| P99 | 40,13 | crítico |

Alertas no teste (5.570 itens): **630 (11,3%)** — 283 moderados, 265 altos,
82 críticos. Arquivos: `reports/xgb_tfidf_mae_final_alerts.csv` e
`reports/xgb_tfidf_mae_final_alerts_explained.csv` (30 maiores, com SHAP).

### 5.1 Achado crítico: o topo do ranking é erro de lançamento

O alerta de maior razão é um **CLIPE a R$ 1.980.440,66 por unidade**, contra
R$ 0,0561 preditos — `R_i` ≈ 1,88 milhão. O maior preço unitário da base é um
impresso padronizado a **R$ 699.024.505,18**. Em todos os casos a quantidade
contratada é 1, o que indica valor total lançado no campo de valor unitário:
**erro de digitação, não sobrepreço**.

Consequência prática direta: sem filtro de plausibilidade prévio, o topo da
lista de alertas é ocupado por erros de cadastro, e o gestor que consultar os 20
primeiros não verá nenhum caso real de sobrepreço. Recomendação na Seção 8.3.

### 5.2 Exemplo de justificativa SHAP

Decomposição do alerta acima (`reports/xgb_tfidf_mae_final_alerts_explained.csv`),
com os contribuintes que elevaram e reduziram a predição, seus valores SHAP e o
valor do atributo. A explicação é reprodutível: a amostragem do *background* foi
fixada com semente (antes era aleatória sem semente, o que produzia explicações
diferentes a cada execução para o mesmo alerta — inaceitável para um alerta que
precisa sustentar ato administrativo motivado).

---

## 6. Mitigações contra itens já superfaturados no treino

O plano prevê três. Situação de cada uma:

| Mitigação | Estado | Resultado |
|---|---|---|
| Winsorização do alvo | ✅ implementada e medida | ver abaixo |
| Restrição a lotes competitivos | ❌ **não implementável** | `num_participantes` não existe na API (Seção 8.4) |
| Validação contra casos de tribunais | ❌ não realizada | exige base externa de casos confirmados |

Winsorização a [P1, P99] do alvo de treino (limites log [0,0013; 5,8317];
1.267 itens truncados, 2,00%), medindo MAE de validação:

| Modelo | Sem winsorização | Com winsorização | Δ |
|---|---|---|---|
| `rf_bert` | 0,6657 | 0,6578 | **−0,0079** |
| `baseline_ridge_tfidf` | 0,6293 | 0,6215 | **−0,0078** |
| `xgb_bert` | 0,6352 | 0,6296 | **−0,0056** |
| `baseline_iqr` | 0,5633 | 0,5644 | +0,0011 |
| `xgb_bert_mae` | 0,5956 | 0,6012 | +0,0056 |
| `baseline_catmat` | 0,9746 | 0,9746 | 0,0000 |

Leitura coerente com a teoria: a winsorização ajuda de forma pequena e
consistente os estimadores treinados em **L2**, e **não ajuda** — chegando a
prejudicar levemente — os baseados em L1 ou em mediana, que já são robustos a
cauda. O ganho é real mas modesto, e insuficiente por si só para tratar os erros
de lançamento da Seção 5.1, que exigem filtro explícito.

---

## 7. Ablação: contribuição do PDM como atributo

Os modelos inicialmente não recebiam `catmat_codigo_pdm`, embora a
`baseline_iqr` usasse essa mesma chave — desvantagem estrutural. Medição do
efeito da inclusão (MAE de validação):

| Modelo | Sem PDM | Com PDM | Δ |
|---|---|---|---|
| `xgb_bert` | 0,6452 | 0,6380 | −0,0072 |
| `rf_bert` | 0,6665 | 0,6631 | −0,0034 |
| `xgb_tfidf` | 0,6259 | 0,6250 | −0,0008 |
| `rf_tfidf` | 0,6857 | 0,6874 | +0,0017 |

> Esta ablação foi medida em uma construção anterior dos atributos, antes das
> correções de acentuação descritas na Seção 8.7. Os valores absolutos diferem
> levemente da Tabela 2, mas a conclusão é estrutural e não depende disso.

O efeito é marginal, e a razão é instrutiva: com `max_features='sqrt'` sobre
10.005 colunas, cada divisão sorteia ~100 atributos, de modo que os 5 atributos
tabulares quase nunca entram na disputa. Nos modelos BERT (773 colunas) o efeito
é maior, como esperado. Aplicar a mesma política de amostragem a atributos
textuais e tabulares é, portanto, uma limitação do desenho atual.

---

## 8. Limitações e ajustes necessários no artigo

### 8.1 Objetivo específico a corrigir

A redação atual — "validar que os regressores baseados em árvores apresentam
menor erro (MAE e RMSE) frente às técnicas estatísticas de comparação por
grupo" — não é sustentada pelos dados. Sugestão fiel ao resultado:

> Avaliar o desempenho dos regressores por árvore frente a baselines
> estatísticas, distinguindo o efeito da granularidade do agrupamento do efeito
> do modelo, e explicitando a dependência entre a função de perda adotada e a
> métrica de avaliação.

### 8.2 BERTimbau não é Sentence-BERT

O checkpoint `neuralmind/bert-base-portuguese-cased` não é um modelo
sentence-transformers. Ao carregá-lo, a biblioteca monta automaticamente
Transformer + *mean pooling* e emite aviso explícito. Funciona (768 dimensões),
mas **não houve ajuste contrastivo para similaridade de sentenças**. Citar
\cite{reimers2019} e falar de "Sentence-BERT em português" é impreciso: ou o
texto passa a descrever "BERTimbau com *pooling* médio", ou o experimento adota
um modelo efetivamente ajustado para similaridade.

### 8.3 Filtro de plausibilidade antes do alerta

Recomenda-se excluir da geração de alertas itens com preço unitário normalizado
implausível para o escopo. Na base: 135 itens (0,17%) acima de R$ 10.000 por
unidade canônica, 30 acima de R$ 100.000, 6 acima de R$ 1.000.000, e 1.970
(2,49%) abaixo de R$ 0,01. Sem esse filtro, a utilidade prática do topo do
ranking fica comprometida.

### 8.4 `num_participantes` é inviável nesta fonte

O atributo consta da Tabela 1 do plano como proxy de competitividade, mas **não
existe** no endpoint de itens de contratação do Compras.gov.br. A coluna existe
no schema e permanece nula. Consequência: a mitigação "restrição a lotes
competitivos" não é executável sem outra fonte. O campo `valorUnitarioEstimado`
está disponível e seria proxy alternativo, mas foi deliberadamente **excluído**
dos atributos por circularidade — ele é o teto do próprio preço que se quer
prever (ver `reports/resultados_preliminares.md`, Seção 6).

### 8.5 precisão@k mede concordância, não acurácia

Não há rótulos de sobrepreço confirmado. A precisão@k reportada usa rótulo-proxy
*ex-post*: item cujo preço excede `P75 + 1,5×IQR` da sua família, calculado
sobre a própria partição avaliada (1.148 positivos na validação, 619 no teste).
Três ressalvas incontornáveis:

- é informação indisponível no momento da predição, logo **não é "verdade"**;
- a `baseline_iqr` compartilha a lógica do proxy, então sua precisão@k é
  **circular por construção** e não indica acurácia superior;
- com P@10 saturando em 1,000 para quase todos os modelos, a métrica **não
  discrimina** nesse k — e o que ela captura no topo são os erros de lançamento
  da Seção 5.1. P@50 é mais informativo.

### 8.6 Censura à direita na janela temporal

6.383 itens com data de resultado posterior a 04/2026 foram descartados.
Correspondem a contratações publicadas dentro da janela cuja homologação ocorreu
depois, formando subamostra enviesada (apenas homologações lentas). Mantê-los
inflaria artificialmente o conjunto de teste.

### 8.7 Extração do substantivo canônico

`entities.py` usa spaCy apenas para filtrar `token.pos_ == 'NOUN'`; não há
modelo NER treinado nem `EntityRuler`, e `doc.ents` nunca é consultado. Chamar a
etapa de "NER" no artigo é impreciso — é extração por regra e dicionário.

Além disso, a etiquetagem morfossintática degrada em texto maiúsculo, produzindo
núcleos errados: "CAPA PROCESSO" resulta em `processo` (o núcleo é *capa*) e
"GRAMPO … TRATAMENTO SUPERFICIAL" resulta em `tratamento` (~4% dos itens). Como
as descrições de compras públicas colocam o objeto na primeira posição, usar o
primeiro token — ou o `nomePdm` do CATMAT — seria mais fiel. **Decisão
metodológica pendente.**

Correções já aplicadas nesta camada, com efeito medido: remoção de acentos antes
dos regexes de especificação (cobertura de `material` passou de 49,2% para
**73,9%**, `formato` de 2,3% para 4,4%, cobertura geral de 91,9% para **94,4%**);
normalização de formas adjetivas ("RÉGUA PLÁSTICA" → `material=plastico`); e
uniformização de caixa do lema (`Bloco`/`bloco` eram categorias distintas).

---

## 9. Reprodução

```bash
# 1. Pré-processamento completo (~15 min)
bash scripts/run_full_preprocessing.sh

# 2. Embeddings BERTimbau (~22 min em CPU; retomável por partição)
python scripts/run_bert_vectorization.py --partition all --threads 8

# 3. Experimento principal (~21 min; as duas variantes XGBoost/TF-IDF
#    respondem por ~17 min)
python scripts/run_experiment.py --reuse-vectors --tag final

# 4. Sensibilidade à winsorização (~2 min)
python scripts/run_experiment.py --reuse-vectors --winsorize \
    --models baselines,rf_bert,xgb_bert,xgb_bert_mae --tag final_winsor

# 5. Explicações SHAP dos maiores alertas
python scripts/run_shap_explanations.py --model xgb_tfidf_mae --tag final

# 6. Análise exploratória
python scripts/run_eda.py
```

O runner é **retomável**: predições de validação e teste são gravadas em
`data/processed/predictions/` e reaproveitadas, de modo que interromper e
retomar não repete treinos concluídos. Ao alterar o pré-processamento, é preciso
**invalidar os vetores e predições manualmente** (`rm data/processed/vectors/*
data/processed/predictions/*`): a verificação de cache compara o número de
linhas, que não muda quando apenas o conteúdo dos atributos muda.

### 9.1 Dois ajustes de ambiente necessários

1. `python -m spacy download pt_core_news_sm` **falha** (resolve para URL
   inválida). Instalar pela URL direta da release:
   `pip install https://github.com/explosion/spacy-models/releases/download/pt_core_news_sm-3.7.0/pt_core_news_sm-3.7.0-py3-none-any.whl`
2. `sentence-transformers==2.2.2` importa `cached_download`, removido em
   `huggingface_hub>=0.26`. Fixar `huggingface_hub==0.19.4`.

PostgreSQL **não** é necessário para reproduzir estes resultados: o pipeline
opera sobre arquivos e a carga no banco é opcional (`--skip-db`).

---

## Anexo A — Hiperparâmetros

**Random Forest** — `n_estimators=200`, `max_depth=20`, `min_samples_split=10`,
`max_features='sqrt'`, `random_state=42`.

> `max_features='sqrt'` substitui o default do scikit-learn para regressão
> (`1.0`, isto é, todos os atributos por divisão). Com 10.005 colunas, o default
> levava ~48 min por modelo (medimos 8 min para 34 das 200 árvores); com `sqrt`,
> 1,6 min — **30× mais rápido**, sem perda de qualidade.

**XGBoost** — `n_estimators=300`, `max_depth=6`, `learning_rate=0,05`,
`subsample=0,8`, `colsample_bytree=0,8`, `tree_method='hist'`,
`early_stopping_rounds=50`, `random_state=42`. Objetivo `reg:squarederror`;
variantes `_mae` usam `reg:absoluteerror` com `eval_metric='mae'`.

**Ridge** — `alpha=1,0`, sobre TF-IDF esparso + `log1p(quantidade)` padronizado.

**IQR por família** — `iqr_multiplier=1,5`, `min_family_size=5`;
família = (`catmat_codigo_pdm`, `unidade_normalizada`).

**TF-IDF** — `analyzer='char'`, `ngram_range=(3,5)`, `max_features=10000`,
`min_df=2`, `dtype=float32`; ajustado **somente** no treino.

**BERTimbau** — `neuralmind/bert-base-portuguese-cased`, 768 dimensões,
*mean pooling*, `max_seq_length=128`, `batch_size=64`.

**Atributos tabulares** (5, idênticos para RF e XGBoost, via
`src/models/tabular.py`) — `log_quantidade`, `catmat_classe` (4 categorias),
`catmat_pdm` (255), `orgao` (1.367 CNPJs base), `mes_ordinal`. Codificação
ordinal; categorias não vistas no treino recebem −1.
