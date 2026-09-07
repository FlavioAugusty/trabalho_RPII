# Database Schema — Overpricing Detection System

## Overview

The PostgreSQL database follows a normalized relational design optimized for:
- **Temporal queries**: Items partitioned by date for train/val/test splits
- **Prediction tracking**: Multiple models can generate predictions for the same items
- **Alert auditability**: SHAP explanations stored alongside each alert

## Entity-Relationship Diagram (Textual)

```
┌─────────────┐
│ ipca_index  │
│─────────────│
│ id          │
│ mes_ref *   │ (YYYY-MM)
│ variacao_%  │
│ indice_enc  │
└─────────────┘

┌─────────────┐          ┌─────────────┐
│  agencies   │          │   catmat    │
│─────────────│          │─────────────│
│ id          │          │ id          │
│ codigo_uasg │          │ codigo_grupo│
│ codigo_orgao│          │ codigo_classe*
│ nome_orgao  │          │ codigo_pdm *│
│ cnpj        │          │ codigo_item │
│ regiao      │          │ descricao   │
│ uf          │          │ unidade_ofc │
└──────┬──────┘          └──────┬──────┘
       │                        │
       │   ┌────────────────────┘
       │   │
       │   │  ┌─────────────────────────────────┐
       └───┼──│          items                  │
           └──│─────────────────────────────────│
              │ id (UUID)                       │
              │ codigo_item_compra              │
              │ numero_contratacao              │
              │──────────────────────────────────│
              │ data_inclusao_pncp              │
              │ data_homologacao *              │
              │ mes_homologacao * (partition)   │
              │──────────────────────────────────│
              │ descricao_bruta                 │
              │ tokens_limpos (array)           │
              │ substantivo_canonico *          │
              │ especificacao_tecnica (jsonb)   │
              │──────────────────────────────────│
              │ unidade_medida_original         │
              │ unidade_normalizada *           │
              │ fator_conversao                 │
              │ quantidade_contratada           │
              │ valor_unitario_observado        │
              │ valor_unitario_normalizado *    │
              │ log_preco_normalizado * (target)│
              │──────────────────────────────────│
              │ catmat_id (FK)                  │
              │ agency_id (FK)                  │
              │ num_participantes (NULL)        │
              │ particao * (train/val/test)     │
              │ tem_resultado                   │
              └──────────┬──────────────────────┘
                         │
              ┌──────────┴──────────┐
              │                     │
     ┌────────▼──────────┐  ┌──────▼──────────┐
     │   predictions     │  │     alerts      │
     │───────────────────│  │─────────────────│
     │ id                │  │ id              │
     │ item_id (FK)      │  │ item_id (FK)    │
     │ model_id *        │  │ prediction_id   │
     │ log_preco_predito │  │ razao_preco *   │
     │ residuo_log       │  │ severidade *    │
     │ razao_preco * (R) │  │ limiar_usado    │
     │ predicao_em       │  │ shap_top (jsonb)│
     │ versao_modelo     │  │ explicacao_texto│
     └───────────────────┘  │ gerado_em       │
                            │ modelo_id       │
                            └─────────────────┘

* = indexed column
```

## Table Descriptions

### `ipca_index`
**Purpose**: IPCA chain index for deflating prices to a common base date.

**Key columns**:
- `mes_referencia`: YYYY-MM format (e.g., '2025-04')
- `indice_encadeado`: Chained index where base period = 1.0
- Derived from BCB API series 433 via `scripts/download_ipca.py`

**Usage**: Join items on `mes_homologacao` to get deflation factor.

---

### `agencies`
**Purpose**: Government agencies (UASG) and parent organizations (órgãos).

**Key columns**:
- `codigo_uasg`: Unique agency identifier
- `codigo_orgao`: Parent organization code
- `regiao`: Derived from UF (N, NE, CO, SE, S)
- `cnpj`: Tax identifier for legal entity

**Source**: `modulo-uasg` from ComprasNet API.

---

### `catmat`
**Purpose**: CATMAT hierarchical catalog (Grupo → Classe → PDM → Item).

**Key columns**:
- `codigo_classe`: 4-digit class (e.g., 7510 = office paper products)
- `codigo_pdm`: Unique PDM identifier (Padrão Descritivo de Material)
- `unidade_fornecimento_oficial`: Official unit from catalog
- Used for baseline prediction (median by CATMAT) and grouping

**Source**: `modulo-material` from ComprasNet API.

**Note**: Catalog coverage is incomplete — many items have NULL `codigo_pdm`.

---

### `items` ⭐ Core table
**Purpose**: Procurement items with preprocessed features and target variable.

**Text preprocessing**:
- `descricao_bruta`: Original unstructured text from API
- `tokens_limpos`: Sanitized tokens (array) after lemmatization/spelling correction
- `substantivo_canonico`: Core noun extracted via NER ("papel", "caneta")
- `especificacao_tecnica`: Structured attributes as JSONB (formato, cor, material, etc.)

**Price normalization**:
- `valor_unitario_observado`: Original price from API (nominal reais)
- `fator_conversao`: Multiplier to convert to canonical unit (e.g., 100 if sold as "caixa com 100")
- `valor_unitario_normalizado`: Deflated + unit-converted price
- `log_preco_normalizado`: **Target variable** = log(1 + normalized_price)

**Temporal partitioning**:
- `particao`: 'train' (05/2025-01/2026), 'val' (02-03/2026), 'test' (04/2026)
- Ensures no data leakage (temporal split mirrors production scenario)

**Known gaps**:
- `num_participantes`: NULL (not exposed by API) — competitiveness proxy missing

---

### `predictions`
**Purpose**: Model outputs for each (item, model) pair.

**Key columns**:
- `model_id`: 'baseline_catmat', 'rf_tfidf', 'rf_bert', 'xgb_tfidf', 'xgb_bert'
- `log_preco_predito`: Prediction in log scale
- `residuo_log`: e_i = log_observed - log_predicted
- `razao_preco`: R_i = observed / predicted ≈ exp(residuo_log)

**Design rationale**:
- Decouples model storage from items (enables comparison without touching item table)
- Each model can be versioned (`versao_modelo`)
- Ratio R_i is the key metric for alert generation

---

### `alerts`
**Purpose**: Overpricing alerts with explainability (SHAP).

**Key columns**:
- `razao_preco`: R_i value that triggered the alert
- `severidade`: 'moderate' (90th-95th %), 'high' (95th-99th %), 'critical' (>99th %)
- `limiar_usado`: τ threshold calibrated on validation set
- `shap_top_contribuicoes`: JSONB with top-5 positive/negative feature contributions
- `explicacao_texto`: Human-readable summary (e.g., "Flagged because quantity is unusually low for this unit price")

**Auditability**:
- Each alert links to its prediction (full traceability: alert → prediction → item → raw data)
- SHAP values enable compliance with Lei 14.133/2021 (motivated administrative acts)

---

## Indexes

### Query patterns optimized:
1. **Temporal queries**: `idx_item_partition_date` on (particao, data_homologacao)
2. **CATMAT analysis**: `idx_item_catmat_partition` on (catmat_id, particao)
3. **Alert investigation**: `idx_alert_severity_ratio` on (severidade, razao_preco)
4. **Model comparison**: `idx_prediction_model_item`, `idx_prediction_ratio`

### Not indexed (rare access):
- `descricao_bruta`: Full-text search not required (preprocessing handles it)
- `especificacao_tecnica`: JSONB not indexed (access via vectorization, not SQL queries)

---

## Data Flow

```
Raw JSONL (data/raw/)
    ↓
Preprocessing (sanitization → entities → units → deflation)
    ↓
Feature engineering (build_features.py)
    ↓
Bulk INSERT → items table
    ↓
Vectorization (TF-IDF/BERT) → store matrices externally (data/processed/)
    ↓
Model training (RF/XGBoost) → predictions table
    ↓
Alert calibration (threshold τ) → alerts table + SHAP
    ↓
Query for audit: SELECT * FROM alerts WHERE severidade='critical' ORDER BY razao_preco DESC
```

---

## Schema Evolution Notes

**Version 1.0** (current):
- Supports office supplies (CATMAT class 75)
- Single temporal window (05/2025-04/2026)
- No incremental loading (full rebuild on new data)

**Future extensions**:
- Add `versao_schema` column to track migrations
- Partition `items` table by `mes_homologacao` (PostgreSQL native partitioning)
- Add materialized view for alert dashboard (pre-aggregated stats)
- Consider separate table for text vectors if embedding search is needed (pgvector extension)

---

## Connection

**Default connection string** (local):
```
postgresql://postgres:postgres@localhost:5432/sobreprecodb
```

**Override via environment variable**:
```bash
export DATABASE_URL="postgresql://user:password@host:port/dbname"
```

**Test connection**:
```python
from src.database import get_engine
engine = get_engine(echo=True)
print(engine.table_names())
```

---

## Maintenance

**Backup**:
```bash
pg_dump sobreprecodb > backup_$(date +%Y%m%d).sql
```

**Restore**:
```bash
psql sobreprecodb < backup_20260906.sql
```

**Reset schema** (DELETES ALL DATA):
```bash
python scripts/init_database.py --drop
```

---

## References

- SQLAlchemy ORM: https://docs.sqlalchemy.org/
- PostgreSQL JSON types: https://www.postgresql.org/docs/current/datatype-json.html
- Temporal partitioning: https://www.postgresql.org/docs/current/ddl-partitioning.html
