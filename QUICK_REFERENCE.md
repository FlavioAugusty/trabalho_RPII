# 🚀 Guia de Referência Rápida

Comandos essenciais para operação do sistema. Para detalhes completos, consulte a documentação específica.

---

## 📥 Instalação (One-Time Setup)

```bash
# 1. Clonar e entrar no diretório
git clone <repo-url> && cd SobreprecoPublico

# 2. Instalar dependências
pip install -r requirements.txt
python -m spacy download pt_core_news_sm

# 3. Configurar banco
cp .env.example .env  # Editar DATABASE_URL
python scripts/init_database.py

# 4. Executar pipeline completo
python src/workflows/pipeline.py --mode full
```

**Tempo**: ~1h30min (primeira vez)

---

## 🔄 Uso Diário

### Atualização Mensal (Automática)

```bash
# Baixa novo mês, retreina modelos, gera alertas
python src/workflows/pipeline.py --mode incremental
```

**Tempo**: ~30min | **Quando**: Dia 5 de cada mês

### Gerar Alertas Apenas

```bash
# Usa modelos existentes, não retreina
python src/workflows/pipeline.py --mode alerts-only --model xgb_bert
```

**Tempo**: ~5min | **Quando**: Testar novos thresholds

### Relatório Executivo

```bash
# Sumário de todos os modelos
python scripts/generate_executive_report.py --all-models

# Apenas XGBoost BERT (recomendado)
python scripts/generate_executive_report.py --model xgb_bert
```

**Output**: Estatísticas impressas + `reports/executive_summary.json`

---

## 🗄️ Consultas SQL Comuns

### Top 20 Alertas Críticos

```sql
SELECT 
    i.descricao_detalhada,
    a.observed_price,
    a.predicted_price,
    a.price_ratio
FROM alerts a
JOIN items i ON a.item_id = i.id
WHERE a.severity = 'critical' AND a.model_name = 'xgb_bert'
ORDER BY a.price_ratio DESC
LIMIT 20;
```

### Alertas por Órgão

```sql
SELECT 
    ag.nome AS orgao,
    COUNT(*) AS total_alertas,
    SUM(CASE WHEN a.severity='critical' THEN 1 ELSE 0 END) AS criticos
FROM alerts a
JOIN items i ON a.item_id = i.id
JOIN agencies ag ON i.orgao_cnpj = ag.cnpj
WHERE a.model_name = 'xgb_bert'
GROUP BY ag.nome
ORDER BY total_alertas DESC;
```

### Exportar para CSV (TCU/CGU)

```sql
\copy (
    SELECT 
        i.descricao_detalhada,
        i.catmat,
        a.observed_price,
        a.predicted_price,
        a.severity
    FROM alerts a
    JOIN items i ON a.item_id = i.id
    WHERE a.model_name = 'xgb_bert' AND a.severity IN ('high', 'critical')
) TO '/tmp/alertas_export.csv' WITH CSV HEADER;
```

**Mais queries**: `docs/API_USAGE.md`

---

## 📊 Análise de Resultados

### Notebook Interativo

```bash
jupyter notebook notebooks/03_model_comparison.ipynb
```

**Inclui**: Comparação de modelos, gráficos, análise fatorial

### Visualizar Métricas

```bash
# Baseline
cat models/baseline_catmat_metrics.json | jq '{mae_log, coverage}'

# Random Forest
cat models/rf_metrics.json | jq '.rf_bert_test.mae_log'

# XGBoost (melhor modelo)
cat models/xgb_metrics.json | jq '.xgb_bert_test.mae_log'
```

### Comparar Todos os Modelos

```bash
jq -s '
  [{
    model: "baseline",
    mae: .[0].mae_log
  }, {
    model: "rf_bert",
    mae: .[1].rf_bert_test.mae_log
  }, {
    model: "xgb_bert",
    mae: .[2].xgb_bert_test.mae_log
  }] | sort_by(.mae)
' models/baseline_catmat_metrics.json \
  models/rf_metrics.json \
  models/xgb_metrics.json
```

---

## 🔧 Scripts Individuais (Debug)

### Ingestão

```bash
python scripts/download_ipca.py
python scripts/download_compras_catalogo.py
python scripts/download_compras_itens.py --meses 1 --ate 2026-05  # Incremental
```

### Preprocessamento

```bash
python scripts/run_sanitization.py
python scripts/run_entity_extraction.py
python scripts/run_normalization.py
python scripts/run_feature_engineering.py
```

### Vectorização

```bash
python src/features/vectorize_tfidf.py
python src/features/vectorize_bert.py
```

### Modelagem

```bash
python src/models/baseline_catmat.py
python src/models/train_random_forest.py
python src/models/train_xgboost.py
```

### Alertas + SHAP

```bash
python src/models/generate_alerts.py --model xgb_bert
python src/models/explain_shap.py \
    --alerts reports/xgb_bert_alerts.csv \
    --model models/xgb_bert.pkl
```

---

## 🐛 Troubleshooting Rápido

| Problema | Solução |
|----------|---------|
| `ModuleNotFoundError: No module named 'src'` | `export PYTHONPATH="${PYTHONPATH}:$(pwd)"` |
| `psycopg2.OperationalError` | Verificar PostgreSQL rodando: `systemctl status postgresql` |
| `FileNotFoundError: *.npz` | Executar vectorização: `python src/features/vectorize_*.py` |
| BERT muito lento | Reduzir batch_size ou usar GPU |
| Meses vazios no download | Forçar período: `--ate 2026-04` (ver PIPELINE.md §5b) |

**Troubleshooting completo**: `docs/DEPLOYMENT.md`

---

## 📂 Estrutura de Arquivos Importantes

```
├── README.md                           # Overview geral
├── PROJECT_SUMMARY.md                  # 📌 Sumário completo
├── VALIDATION_CHECKLIST.md             # Validação pós-deploy
├── QUICK_REFERENCE.md                  # Este arquivo
│
├── data/
│   ├── raw/                            # Dados brutos (JSONL.gz)
│   ├── interim/                        # Preprocessamento
│   └── processed/                      # Features + vetores
│
├── models/
│   ├── *.pkl                           # Modelos treinados
│   └── *_metrics.json                  # Métricas de avaliação
│
├── reports/
│   ├── *_alerts.csv                    # Alertas gerados
│   ├── *_alerts_explained.csv          # Com SHAP
│   └── model_comparison.md             # Relatório comparativo
│
├── docs/
│   ├── ARCHITECTURE.md                 # Design do sistema
│   ├── API_USAGE.md                    # Queries SQL
│   └── DEPLOYMENT.md                   # Instalação + Troubleshooting
│
├── src/
│   ├── preprocessing/                  # Sanitização, entidades, etc.
│   ├── features/                       # Feature eng + vectorização
│   ├── models/                         # Treinamento + alertas
│   └── workflows/pipeline.py           # Orquestração Prefect
│
└── scripts/                            # Scripts executáveis
```

---

## 🎯 Modelos Disponíveis

| Nome | Representação | Algoritmo | Uso Recomendado |
|------|---------------|-----------|-----------------|
| `baseline_catmat` | CATMAT median | Heurística | Baseline (prática atual) |
| `rf_tfidf` | TF-IDF | Random Forest | Rápido, baseline ML |
| `rf_bert` | BERTimbau | Random Forest | Semântica + robustez |
| `xgb_tfidf` | TF-IDF | XGBoost | Alta performance |
| **`xgb_bert`** | **BERTimbau** | **XGBoost** | **🏆 PRODUÇÃO** (melhor F1) |

**Threshold padrão**: P95 (calibrado no validation set)

---

## 📚 Leitura Recomendada (Por Perfil)

### 🎓 Pesquisador / Acadêmico
1. `PROJECT_SUMMARY.md` - Visão geral e contribuições
2. `reports/model_comparison.md` - Análise fatorial
3. `PIPELINE.md` - Achados críticos de ingestão
4. `RP_II (6).pdf` - Paper original

### 💻 Desenvolvedor
1. `DEPLOYMENT.md` - Instalação
2. `ARCHITECTURE.md` - Design do sistema
3. `docs/API_USAGE.md` - Queries úteis
4. Este arquivo (`QUICK_REFERENCE.md`)

### 👔 Gestor / Auditor
1. `README.md` - Overview executivo
2. `reports/executive_summary.json` - Estatísticas
3. `VALIDATION_CHECKLIST.md` - Critérios de aceitação
4. `scripts/generate_executive_report.py` - Relatórios customizados

---

## 🔗 Links Úteis

- **APIs de dados**: https://dadosabertos.compras.gov.br/swagger-ui/
- **SHAP docs**: https://shap.readthedocs.io/
- **Prefect docs**: https://docs.prefect.io/
- **BERTimbau**: https://huggingface.co/neuralmind/bert-base-portuguese-cased

---

## 📞 Precisa de Ajuda?

1. **Erro de instalação**: `docs/DEPLOYMENT.md` seção Troubleshooting
2. **Erro de execução**: Logs em `stderr`, ou `logs/pipeline.log` se redirecionado
3. **Dúvida sobre arquitetura**: `docs/ARCHITECTURE.md`
4. **Query SQL customizada**: `docs/API_USAGE.md` seção exemplos
5. **Contribuir**: Abrir issue/PR no repositório

---

**Última atualização**: 2026-09-06  
**Versão do sistema**: 1.0.0
