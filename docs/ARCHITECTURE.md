# Arquitetura do Sistema

## Visão Geral

Sistema de detecção de sobrepreço em compras públicas seguindo arquitetura **Cookiecutter Data Science** com extensões para ML em produção:

```
┌─────────────────────────────────────────────────────────────────┐
│                         DATA PIPELINE                            │
├─────────────────────────────────────────────────────────────────┤
│  Raw Data    →   Preprocessing   →   Features   →   Models      │
│  (JSONL.gz)      (Interim)           (Processed)    (Trained)   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                    ┌─────────────────────┐
                    │   PostgreSQL DB     │
                    │  (Production Data)  │
                    └─────────────────────┘
                              ↓
                    ┌─────────────────────┐
                    │  Alerts + SHAP      │
                    │  (Reports/API)      │
                    └─────────────────────┘
```

## Organização de Módulos

### 1. `src/sources/` - Ingestão de Dados

**Responsabilidade**: Abstrair APIs externas e gerenciar downloads paginados.

```
_http.py               # Cliente HTTP com retry/backoff (usado por todos)
├─ ipca.py             # BCB: Série histórica IPCA (deflação)
├─ compras_api.py      # Compras.gov.br: CATMAT, UASG, itens de contratação
└─ pncp.py             # PNCP: Atas, contratos (reservado, não usado ainda)
```

**Padrões**:
- Todas as chamadas passam por `_http.HTTPClient` (retry exponencial, logging)
- Paginação automática (yield de páginas)
- Idempotência via `jsonl_store.py` (marcadores `.done`)

**Decisão de design**: Cliente unificado em vez de múltiplos ad-hoc (reduz duplicação de lógica de retry).

### 2. `src/preprocessing/` - Transformações Textuais

**Responsabilidade**: Normalizar texto e extrair informações estruturadas.

```
sanitization.py        # Limpeza léxica (Unicode, pontuação, lemmas)
├─ entities.py         # NER customizado (substantivo canônico + specs técnicas)
├─ units.py            # Normalização de unidades de medida
└─ deflation.py        # Correção monetária via IPCA
```

**Fluxo**: raw → sanitized → entities → normalized → deflated (JSONL em cada etapa).

**Decisão de design**: 
- Pipeline linear com checkpoints (permite restart do meio)
- spaCy para NLP (pt_core_news_sm)
- Regexes manuais para unidades (não há lib confiável para PT-BR)

### 3. `src/features/` - Feature Engineering

**Responsabilidade**: Construir features ML-ready e vetorizar texto.

```
build_features.py      # Agregação: tabular + text → features unificadas
├─ load_to_database.py # Carga PostgreSQL (UPSERT idempotente)
├─ vectorize_tfidf.py  # TF-IDF character n-grams (3-5, 10k features)
└─ vectorize_bert.py   # BERTimbau embeddings (768-dim)
```

**Decisão de design**:
- Features tabulares e vetores separados (sparse vs dense)
- Vetorização offline (não real-time) por ser CPU/GPU-intensiva
- Vetores salvos como `.npz` (TF-IDF) e `.npy` (BERT) para eficiência

### 4. `src/models/` - Modelos e Alertas

**Responsabilidade**: Treinar regressores, gerar alertas, explicar com SHAP.

```
baseline_catmat.py     # Baseline: mediana por CATMAT (heurística atual)
├─ train_random_forest.py   # RF com TF-IDF e BERT
├─ train_xgboost.py         # XGBoost com TF-IDF e BERT
├─ generate_alerts.py       # Calibração de thresholds + classificação severidade
└─ explain_shap.py          # TreeSHAP para alertas (explicações em PT)
```

**2×2 Factorial Design**:
- **Eixo 1 (Representação)**: TF-IDF vs BERTimbau
- **Eixo 2 (Algoritmo)**: Random Forest vs XGBoost
- **Total**: 4 modelos ML + 1 baseline

**Decisão de design**:
- Target: `log(1 + preço_unitário_normalizado)` (paper recomendação)
- Early stopping XGBoost (evita overfitting)
- SHAP apenas para alertas (não todo test set) - eficiência

### 5. `src/workflows/` - Orquestração

**Responsabilidade**: Automatizar pipeline end-to-end com Prefect.

```
pipeline.py            # Fluxo Prefect com 15 tasks
├─ incremental_update_flow()    # Mensal (1 mês novo)
├─ alert_generation_flow()      # Só alertas (skip training)
└─ full_rebuild_flow()          # Full (12 meses)
```

**Tasks Prefect** (ordem de execução):
1. `download_ipca`
2. `download_catalog`
3. `download_items` (parametrizado por `months`)
4. `run_sanitization`
5. `run_entity_extraction`
6. `run_normalization`
7. `run_feature_engineering`
8. `run_tfidf_vectorization`
9. `run_bert_vectorization`
10. `train_baseline`
11. `train_random_forest`
12. `train_xgboost`
13. `generate_alerts` (modelo configurável)
14. `generate_shap_explanations`

**Decisão de design**: 
- SequentialTaskRunner (não paralelo) por dependências lineares
- Retry=2 em I/O tasks (robustez a falhas transitórias)
- JSON execution summary para auditoria

### 6. `src/database.py` - Persistência

**Responsabilidade**: Interface ORM para PostgreSQL.

**Schema** (ver `references/schema.md` completo):
- `ipca_index`: Série IPCA (join para deflação)
- `agencies`: Órgãos/UASG (dimensão categórica)
- `catmat`: Catálogo de materiais (dimensão de produto)
- `items`: Itens de licitação (fato principal)
- `predictions`: Preços preditos por modelo (1 linha por (item_id, modelo))
- `alerts`: Alertas gerados (threshold excedido)

**Decisão de design**:
- SQLAlchemy ORM (abstração, migrations)
- UPSERT via `on_conflict_do_update` (idempotência)
- JSONB para explicações SHAP (flexibilidade)

### 7. `src/jsonl_store.py` - Cache de Arquivos

**Responsabilidade**: Gerenciar partições JSONL.gz com idempotência.

**Protocolo `.done`**:
```python
# Escrita
with jsonl_store.writer('data/raw/items/7510_2025-05.jsonl.gz') as w:
    for record in api_pages:
        w.write(record)
# .done só criado se loop completo sem exceção

# Leitura (skip se .done existe)
if jsonl_store.is_done('data/raw/items/7510_2025-05.jsonl.gz'):
    skip_download()
```

**Decisão de design**: 
- Marcador externo (não propriedade do arquivo) - detecta downloads incompletos
- Gzip por padrão (economia de ~75% espaço)

## Fluxo de Dados Completo

### Fase 1: Ingestão (scripts/download_*.py)

```
API Externa → HTTP Retry → Paginação → JSONL.gz → .done marker
```

**Outputs**:
- `data/raw/ipca/ipca.jsonl.gz` (série única)
- `data/raw/compras_catalogo/*.jsonl.gz` (catálogos)
- `data/raw/compras_itens_contratacao/<catmat>_<YYYY-MM>.jsonl.gz` (48 partições)

### Fase 2: Preprocessing (scripts/run_*.py)

```
Raw JSONL → spaCy/regexes → Interim JSONL → Features JSONL
```

**Transformações**:
1. **Sanitização**: Unicode NFD → NFC, lowercasing, lemmas
2. **Entidades**: Parse spaCy → substantivo (head noun) + specs (numéricas)
3. **Normalização**: Regex units → conversão para unidade padrão
4. **Deflação**: Join IPCA → valor_normalizado = valor_original × fator_ipca

**Outputs**: `data/interim/*_sanitized.jsonl.gz`, `*_entities.jsonl.gz`, etc.

### Fase 3: Feature Engineering (scripts/run_feature_engineering.py)

```
Interim JSONL → Aggregate → Splits (train/val/test) → PostgreSQL
```

**Features**:
- **Text**: `tokens_limpos`, `substantivo_canonico`, `especificacao_tecnica`
- **Numeric**: `log_quantidade`, `valor_unitario_normalizado_log`
- **Categorical**: `catmat`, `orgao`, `mes_homologacao`

**Temporal split**:
- Train: 05/2025-01/2026 (9 meses)
- Val: 02-03/2026 (2 meses)
- Test: 04/2026 (1 mês)

**Output**: `data/processed/features.jsonl.gz` + PostgreSQL `items` table

### Fase 4: Vectorização (src/features/vectorize_*.py)

```
Features JSONL → Fit/Transform → .npz/.npy
```

**TF-IDF** (10k-dim sparse):
```python
TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5),  # Character trigrams to 5-grams
    max_features=10000,
    min_df=2
)
```

**BERTimbau** (768-dim dense):
```python
SentenceTransformer('neuralmind/bert-base-portuguese-cased')
.encode(descriptions, show_progress_bar=True)
```

**Outputs**: 
- `data/processed/tfidf_*.npz`
- `data/processed/bert_*.npy`

### Fase 5: Modelagem (src/models/*.py)

```
Vectors + Tabular → Concat → Train → Predict → Calibrate → Alerts
```

**Feature concatenation**:
```python
# TF-IDF (sparse 10k) + tabular (dense 4)
X = hstack([tfidf_vectors, tabular_features])

# BERT (dense 768) + tabular (dense 4)
X = np.hstack([bert_vectors, tabular_features])
```

**Hyperparameters** (ver `reports/model_comparison.md` anexo A):
- RF: 200 trees, depth=20
- XGBoost: 300 trees, depth=6, lr=0.05, early_stop=50

**Outputs**: `models/*.pkl`, `models/*_metrics.json`

### Fase 6: Alertas (src/models/generate_alerts.py)

```
Predictions → Residuals → Calibrate (P90/P95/P99) → Classify severity → CSV
```

**Price Ratio**: `R_i = preço_observado / preço_predito = exp(residual_log)`

**Severity bands**:
- Moderate: P90 < R_i ≤ P95
- High: P95 < R_i ≤ P99
- Critical: R_i > P99

**Outputs**: `reports/*_alerts.csv`, `reports/*_thresholds.json`

### Fase 7: Explainability (src/models/explain_shap.py)

```
Alerted items → TreeSHAP → Feature contributions → Translate PT → JSON/TXT
```

**SHAP values** (top-5 contributors):
```
Positive (↑ prediction): quantidade alta, CATMAT raro, órgão pequeno
Negative (↓ prediction): período de baixa demanda, CATMAT competitivo
```

**Outputs**: 
- `reports/*_alerts_explained.csv` (com colunas SHAP)
- `reports/*_explanations.json` (para JSONB database)
- `reports/*_explanations.txt` (para auditores)

## Decisões Arquiteturais Chave

### 1. Por que Cookiecutter Data Science?

✅ **Separação clara** raw → interim → processed (checkpoints)  
✅ **Reprodutibilidade** (cada fase com inputs/outputs bem definidos)  
✅ **Padrão conhecido** (facilita onboarding)

### 2. Por que JSONL.gz em vez de CSV/Parquet?

✅ **Streaming** (não precisa carregar tudo na memória)  
✅ **Schema-less** (campos podem variar por registro - API evolui)  
✅ **Append-only** (gzip eficiente para texto repetitivo)

### 3. Por que PostgreSQL + JSONL (não só banco)?

✅ **JSONL**: Cache de ingestão, imutável, versionável com git-lfs  
✅ **PostgreSQL**: Consultas analíticas (alertas, joins), produção  
✅ **Híbrido**: Best of both worlds

### 4. Por que TF-IDF + BERT (não só BERT)?

✅ **TF-IDF rápido** (~1min treino), baseline forte para variações léxicas  
✅ **BERT semântico** mas custoso (~15min com CPU, requer GPU para escala)  
✅ **Factorial design** responde: "trade-off vale a pena?"

### 5. Por que offline vectorization (não real-time)?

✅ **Batch efficiency** (BERT em batch 10x+ mais rápido que item-a-item)  
✅ **Reprodutibilidade** (vetores fixos para split, não refitados)  
❌ **Trade-off**: Requer re-vetorização mensal (aceitável para produção)

### 6. Por que Prefect (não Airflow)?

✅ **Simplicidade local** (sem servidor dedicado para dev)  
✅ **Python-first** (não YAML/Jinja)  
✅ **Logging** integrado (stderr/stdout capturado)  
❌ **Escala limitada** vs Airflow para 1000s de tasks

## Performance Considerations

### Bottlenecks Identificados

1. **BERT vectorization** (~15min CPU para 85k items)
   - **Solução**: GPU, ou cache de vetores (já implementado)

2. **XGBoost training** (~5min com 10k features)
   - **Solução**: `tree_method='hist'` (mais rápido que 'exact')

3. **SHAP explanation** (~10s por item com TreeSHAP)
   - **Solução**: Explicar só alertas (~5% do test set), não tudo

### Otimizações Implementadas

- **Sparse matrices** para TF-IDF (memória 10x menor)
- **Batch API calls** (500 itens/página, não 1-a-1)
- **Idempotency** (`.done` markers, UPSERT SQL)
- **Early stopping** XGBoost (evita overfitting + economiza tempo)

## Extensões Futuras

### Curto Prazo (MVP++)
- [ ] API REST para consulta de alertas (`FastAPI`)
- [ ] Dashboard interativo (`Streamlit` ou `Dash`)
- [ ] Export alertas para TCU/CGU (formato XML padrão)

### Médio Prazo (Produção)
- [ ] Modelo de time series (sazonalidade, tendências)
- [ ] Active learning (feedback de auditores → retrain)
- [ ] Multi-categoria (expandir além de CATMAT 75xx)

### Longo Prazo (Pesquisa)
- [ ] Graph Neural Networks (rede de órgãos + fornecedores)
- [ ] Causal inference (counterfactual explanations)
- [ ] Federated learning (dados sensíveis não centralizados)

---

**Última atualização**: 2026-09-06  
**Manutenção**: Ver `PIPELINE.md` para mudanças na ingestão
