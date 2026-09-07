# Guia de Uso da API e Consultas SQL

## Visão Geral

Os alertas de sobrepreço são armazenados no PostgreSQL e podem ser consultados via SQL diretamente ou através de uma API REST (a ser implementada). Este documento mostra os principais padrões de consulta.

## Schema Relevante

```sql
-- Alertas gerados
CREATE TABLE alerts (
    id SERIAL PRIMARY KEY,
    item_id INTEGER REFERENCES items(id),
    model_name VARCHAR(50),           -- 'xgb_bert', 'rf_tfidf', etc.
    severity VARCHAR(20),              -- 'moderate', 'high', 'critical'
    predicted_price DECIMAL(12,2),
    observed_price DECIMAL(12,2),
    price_ratio DECIMAL(8,4),          -- R_i = observed / predicted
    threshold_used DECIMAL(8,4),       -- P90/P95/P99 usado
    shap_explanation JSONB,            -- Explicação estruturada
    created_at TIMESTAMP DEFAULT NOW()
);

-- Items de licitação (metadata)
CREATE TABLE items (
    id SERIAL PRIMARY KEY,
    descricao_detalhada TEXT,
    substantivo_canonico VARCHAR(100),
    catmat VARCHAR(20),
    orgao_cnpj VARCHAR(20),
    quantidade DECIMAL(12,4),
    unidade_medida VARCHAR(50),
    valor_unitario_resultado DECIMAL(12,2),
    data_homologacao DATE,
    split VARCHAR(10)  -- 'train', 'val', 'test'
);
```

## Consultas Básicas

### 1. Top N Alertas Críticos

```sql
SELECT 
    a.id,
    i.descricao_detalhada,
    i.catmat,
    a.observed_price,
    a.predicted_price,
    a.price_ratio,
    a.severity
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE a.severity = 'critical'
  AND a.model_name = 'xgb_bert'
ORDER BY a.price_ratio DESC
LIMIT 20;
```

**Output**:
| id | descricao_detalhada | catmat | observed_price | predicted_price | price_ratio | severity |
|----|---------------------|--------|----------------|-----------------|-------------|----------|
| 1234 | PAPEL A4 75G 500FLS | 7510.01.01 | 45.00 | 18.50 | 2.43 | critical |
| ... | ... | ... | ... | ... | ... | ... |

### 2. Alertas por Órgão

```sql
SELECT 
    ag.nome AS orgao,
    COUNT(*) AS total_alertas,
    SUM(CASE WHEN a.severity = 'critical' THEN 1 ELSE 0 END) AS criticos,
    AVG(a.price_ratio) AS avg_price_ratio,
    SUM((a.observed_price - a.predicted_price) * i.quantidade) AS sobrecusto_estimado
FROM alerts a
JOIN items i ON a.item_id = i.id
JOIN agencies ag ON i.orgao_cnpj = ag.cnpj
WHERE a.model_name = 'xgb_bert'
  AND a.severity IN ('high', 'critical')
GROUP BY ag.nome
ORDER BY sobrecusto_estimado DESC;
```

**Output**:
| orgao | total_alertas | criticos | avg_price_ratio | sobrecusto_estimado |
|-------|---------------|----------|-----------------|---------------------|
| Ministério da Saúde | 142 | 37 | 1.85 | 1,234,567.89 |
| ... | ... | ... | ... | ... |

### 3. Alertas por Categoria CATMAT

```sql
SELECT 
    c.codigo AS catmat,
    c.descricao AS categoria,
    COUNT(*) AS total_alertas,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY a.price_ratio) AS median_ratio,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY a.price_ratio) AS p95_ratio
FROM alerts a
JOIN items i ON a.item_id = i.id
JOIN catmat c ON i.catmat = c.codigo
WHERE a.model_name = 'xgb_bert'
GROUP BY c.codigo, c.descricao
ORDER BY total_alertas DESC;
```

### 4. Evolução Temporal de Alertas

```sql
SELECT 
    DATE_TRUNC('month', i.data_homologacao) AS mes,
    COUNT(*) AS total_alertas,
    AVG(a.price_ratio) AS avg_ratio
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE a.model_name = 'xgb_bert'
  AND a.severity = 'critical'
GROUP BY DATE_TRUNC('month', i.data_homologacao)
ORDER BY mes;
```

## Consultas Avançadas (SHAP)

### 5. Extrair Explicações SHAP

```sql
SELECT 
    a.id,
    i.descricao_detalhada,
    a.price_ratio,
    a.shap_explanation->>'substantivo_canonico' AS contrib_substantivo,
    a.shap_explanation->>'log_quantidade' AS contrib_quantidade,
    a.shap_explanation->>'catmat' AS contrib_catmat,
    a.shap_explanation->'top_positive_features' AS top_positive,
    a.shap_explanation->'top_negative_features' AS top_negative
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE a.severity = 'critical'
  AND a.shap_explanation IS NOT NULL
ORDER BY a.price_ratio DESC
LIMIT 10;
```

**Output** (exemplo):
```json
{
  "top_positive_features": [
    {"feature": "log_quantidade", "shap_value": 0.45, "texto": "Quantidade alta"},
    {"feature": "mes_ordinal", "shap_value": 0.32, "texto": "Período de alta demanda"},
    ...
  ],
  "top_negative_features": [
    {"feature": "catmat_encoded", "shap_value": -0.28, "texto": "CATMAT competitivo"},
    ...
  ]
}
```

### 6. Ranking de Features Globais

```sql
-- Agregação de SHAP values em todos os alertas
WITH shap_features AS (
    SELECT 
        jsonb_array_elements(a.shap_explanation->'top_positive_features') AS feature_obj
    FROM alerts a
    WHERE a.shap_explanation IS NOT NULL
)
SELECT 
    feature_obj->>'feature' AS feature_name,
    COUNT(*) AS frequency,
    AVG((feature_obj->>'shap_value')::NUMERIC) AS avg_shap_value
FROM shap_features
GROUP BY feature_obj->>'feature'
ORDER BY frequency DESC;
```

## Filtros Úteis

### Por Threshold

```sql
-- Apenas alertas acima do P99
SELECT * FROM alerts
WHERE price_ratio > threshold_used
  AND severity = 'critical';
```

### Por Split (Validação)

```sql
-- Alertas no test set apenas
SELECT a.*, i.split
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE i.split = 'test';
```

### Excluir Outliers Conhecidos

```sql
-- Filtrar itens com CATMAT ausente (baseline não aplicável)
SELECT a.*
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE i.catmat IS NOT NULL
  AND i.catmat != ''
  AND a.model_name != 'baseline_catmat';  -- Baseline não confiável sem CATMAT
```

## Comparação de Modelos

### 7. Overlap de Alertas entre Modelos

```sql
SELECT 
    a1.item_id,
    i.descricao_detalhada,
    a1.price_ratio AS xgb_bert_ratio,
    a2.price_ratio AS rf_bert_ratio,
    a3.price_ratio AS baseline_ratio
FROM alerts a1
JOIN items i ON a1.item_id = i.id
LEFT JOIN alerts a2 ON a1.item_id = a2.item_id AND a2.model_name = 'rf_bert'
LEFT JOIN alerts a3 ON a1.item_id = a3.item_id AND a3.model_name = 'baseline_catmat'
WHERE a1.model_name = 'xgb_bert'
  AND a1.severity = 'critical'
ORDER BY a1.price_ratio DESC;
```

**Insight**: Quantos alertas do XGBoost são confirmados por outros modelos (ensemble agreement).

### 8. Precision/Recall por Modelo (sem ground truth)

```sql
-- Proxy: alertas gerados vs total de itens
SELECT 
    model_name,
    COUNT(*) AS alertas_gerados,
    (SELECT COUNT(*) FROM items WHERE split='test') AS total_items_test,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM items WHERE split='test'), 2) AS alert_rate_pct
FROM alerts
GROUP BY model_name
ORDER BY alert_rate_pct;
```

## Exportar para Auditores

### 9. CSV para TCU/CGU

```sql
COPY (
    SELECT 
        i.id AS item_id,
        i.descricao_detalhada,
        i.catmat,
        ag.nome AS orgao,
        i.quantidade,
        i.unidade_medida,
        i.valor_unitario_resultado AS preco_observado,
        a.predicted_price AS preco_referencia,
        a.price_ratio AS razao_preco,
        a.severity AS severidade,
        a.shap_explanation->'human_readable_pt' AS explicacao
    FROM alerts a
    JOIN items i ON a.item_id = i.id
    JOIN agencies ag ON i.orgao_cnpj = ag.cnpj
    WHERE a.model_name = 'xgb_bert'
      AND a.severity IN ('high', 'critical')
    ORDER BY a.price_ratio DESC
) TO '/tmp/alertas_tcu_export.csv' WITH CSV HEADER;
```

## Performance Tips

### Índices Recomendados

```sql
-- Para filtros frequentes
CREATE INDEX idx_alerts_severity ON alerts(severity);
CREATE INDEX idx_alerts_model_name ON alerts(model_name);
CREATE INDEX idx_alerts_item_id ON alerts(item_id);
CREATE INDEX idx_items_catmat ON items(catmat);
CREATE INDEX idx_items_split ON items(split);

-- Para JSONB queries
CREATE INDEX idx_alerts_shap_gin ON alerts USING GIN (shap_explanation);
```

### Materializar Agregações

```sql
-- View materializada para dashboard
CREATE MATERIALIZED VIEW alertas_por_orgao AS
SELECT 
    ag.cnpj,
    ag.nome,
    COUNT(*) AS total_alertas,
    SUM(CASE WHEN a.severity='critical' THEN 1 ELSE 0 END) AS criticos,
    AVG(a.price_ratio) AS avg_ratio
FROM alerts a
JOIN items i ON a.item_id = i.id
JOIN agencies ag ON i.orgao_cnpj = ag.cnpj
WHERE a.model_name = 'xgb_bert'
GROUP BY ag.cnpj, ag.nome;

-- Refresh periódico
REFRESH MATERIALIZED VIEW alertas_por_orgao;
```

## API REST (Futuro)

### Endpoints Planejados

```
GET  /api/v1/alerts?severity=critical&limit=20
GET  /api/v1/alerts/{id}/explanation
GET  /api/v1/agencies/{cnpj}/alerts
GET  /api/v1/catmat/{codigo}/statistics
POST /api/v1/predict  # Predição individual (não batch)
```

**Framework**: FastAPI (async, OpenAPI docs automático)

### Exemplo de Request/Response

```bash
curl -X GET "http://localhost:8000/api/v1/alerts?severity=critical&limit=5"
```

```json
{
  "total": 1234,
  "page": 1,
  "items": [
    {
      "id": 12345,
      "item": {
        "descricao": "PAPEL A4 75G 500FLS",
        "catmat": "7510.01.01"
      },
      "prices": {
        "observed": 45.00,
        "predicted": 18.50,
        "ratio": 2.43
      },
      "severity": "critical",
      "explanation": {
        "top_factors": [
          "Quantidade acima do normal (+30%)",
          "CATMAT com poucos fornecedores",
          "Período de pico de demanda"
        ]
      }
    },
    ...
  ]
}
```

## Backup e Auditoria

### Snapshot de Alertas

```sql
-- Backup incremental (apenas novos alertas)
CREATE TABLE alerts_archive AS
SELECT * FROM alerts
WHERE created_at >= '2026-01-01';
```

### Log de Predições

```sql
-- Rastreabilidade: quem gerou qual alerta
CREATE TABLE prediction_log (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(50),
    model_version VARCHAR(20),      -- Git commit hash
    execution_timestamp TIMESTAMP,
    config JSONB,                   -- Hyperparameters usados
    metrics JSONB,                  -- MAE, RMSE do run
    alerts_generated INTEGER
);

-- Inserir após cada execução do pipeline
INSERT INTO prediction_log (model_name, model_version, execution_timestamp, metrics, alerts_generated)
VALUES ('xgb_bert', 'abc123def', NOW(), '{"mae_log": 0.234, "rmse_log": 0.456}', 142);
```

---

**Próximos Passos**:
1. Implementar API REST com FastAPI
2. Dashboard interativo com Streamlit
3. Integração com sistema de tickets (para follow-up de auditores)

**Última atualização**: 2026-09-06
