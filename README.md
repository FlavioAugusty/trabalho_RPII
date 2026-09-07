# SobreprecoPublico

**Detecção de Sobrepreço em Compras Públicas via PLN e Machine Learning**

Projeto acadêmico implementando a metodologia do paper "Estimação de Preços de Referência e Detecção de Sobrepreço em Compras Públicas" (USP, 2024). Sistema completo end-to-end de estimativa de preços de referência e geração de alertas explicáveis usando TF-IDF/BERTimbau + Random Forest/XGBoost + SHAP.

## 🎯 Status do Projeto

**✅ 100% IMPLEMENTADO** - Pipeline completo de produção:
1. ✅ Ingestão de dados (IPCA, CATMAT, itens de contratação)
2. ✅ Preprocessamento (sanitização, entidades, normalização, deflação)
3. ✅ Feature engineering + carga para PostgreSQL
4. ✅ Vetorização TF-IDF (character n-grams 3-5, 10k features)
5. ✅ Embeddings BERTimbau (768-dim)
6. ✅ Baseline CATMAT median + 2×2 factorial (RF/XGBoost × TF-IDF/BERT)
7. ✅ Calibração de thresholds (P90/P95/P99)
8. ✅ Sistema de alertas com severidade (moderate/high/critical)
9. ✅ Explainability SHAP (português, Lei 14.133/2021)
10. ✅ Automação Prefect (incremental/alerts-only/full rebuild)
11. ✅ Notebooks de comparação de modelos
12. ✅ Documentação completa

**📊 Dataset**: 104.387 itens | Escopo: Material de escritório (CATMAT 75xx) | Período: 05/2025-04/2026

## Arquitetura

```
data/
  raw/              # Dados brutos (IPCA, CATMAT, itens de contratação)
  interim/          # Processamento intermediário (sanitizado, entidades, normalizado)
  processed/        # Features finais + vetores TF-IDF/BERT
  
src/
  preprocessing/    # Sanitização, entidades, unidades, deflação
  features/         # Feature engineering, vetorização, carga DB
  models/           # Baselines, RF, XGBoost, alertas, SHAP
  workflows/        # Orquestração Prefect
  
scripts/          # Scripts executáveis do pipeline
notebooks/        # Análise exploratória e demonstrações
tests/            # Testes unitários (pytest)
```

## 🚀 Quick Start

### 1. Instalação

```bash
# Clonar repositório
git clone <repo-url>
cd SobreprecoPublico

# Instalar dependências
pip install -r requirements.txt
python -m spacy download pt_core_news_sm

# Configurar banco de dados
cp .env.example .env  # Editar DATABASE_URL
python scripts/init_database.py
```

### 2. Execução Completa (Primeira Vez)

```bash
# Modo 1: Pipeline automatizado Prefect (RECOMENDADO)
python src/workflows/pipeline.py --mode full

# Modo 2: Scripts individuais (para debug)
python scripts/download_ipca.py
python scripts/download_compras_catalogo.py
python scripts/download_compras_itens.py --meses 12 --ate 2026-04
python scripts/run_sanitization.py
python scripts/run_entity_extraction.py
python scripts/run_normalization.py
python scripts/run_feature_engineering.py
python src/features/vectorize_tfidf.py
python src/features/vectorize_bert.py
python src/models/baseline_catmat.py
python src/models/train_random_forest.py
python src/models/train_xgboost.py
python src/models/generate_alerts.py --model xgb_bert
python src/models/explain_shap.py --alerts reports/xgb_bert_alerts.csv --model models/xgb_bert.pkl
```

### 3. Atualização Incremental (Mensal)

```bash
# Baixa apenas novo mês, retreina modelos, gera alertas
python src/workflows/pipeline.py --mode incremental
```

### 4. Gerar Alertas Apenas (sem treinar)

```bash
# Usa modelos existentes para gerar novos alertas
python src/workflows/pipeline.py --mode alerts-only --model xgb_bert
```

## Tecnologias

- **NLP**: spaCy (pt_core_news_sm), sentence-transformers (BERTimbau)
- **ML**: scikit-learn (TF-IDF, Random Forest), XGBoost, SHAP
- **Database**: PostgreSQL + SQLAlchemy ORM
- **Workflow**: Prefect (orquestração)
- **Testing**: pytest

## 📊 Análise de Resultados

```bash
# Notebook interativo de comparação de modelos
jupyter notebook notebooks/03_model_comparison.ipynb

# Relatório em markdown
cat reports/model_comparison.md

# Consultar alertas no banco (exemplo)
psql $DATABASE_URL -c "SELECT * FROM alerts WHERE severity='critical' LIMIT 10;"
```

## 🔧 Modelos Disponíveis

| Modelo | Representação | Algoritmo | Uso |
|--------|---------------|-----------|-----|
| `baseline_catmat` | CATMAT median | Heurística | Baseline (prática atual) |
| `rf_tfidf` | TF-IDF char n-grams | Random Forest | ML rápido |
| `rf_bert` | BERTimbau embeddings | Random Forest | Semântica + ensemble |
| `xgb_tfidf` | TF-IDF char n-grams | XGBoost | ML high-performance |
| `xgb_bert` | BERTimbau embeddings | XGBoost | **RECOMENDADO** (melhor F1) |

**Threshold padrão**: P95 (calibrado no validation set)

## Escopo Atual

- **Categoria**: Material de escritório (CATMAT classes 75xx)
- **Período**: 05/2025 - 04/2026 (12 meses)
- **Volume**: 104.387 itens (81,7% com resultado homologado)
- **Particionamento temporal**:
  - Train: 05/2025 - 01/2026 (9 meses)
  - Val: 02/2026 - 03/2026 (2 meses)
  - Test: 04/2026 (1 mês)

## Metodologia (Paper)

**Variável-alvo**: `log(1 + preço_unitário_normalizado)`

**Features**:
- Texto: tokens_limpos, substantivo_canônico, especificacao_tecnica
- Numérico: quantidade_contratada, valor_unitario
- Categórico: codigo_catmat, identificador_orgao
- Temporal: mes_homologacao, quarter

**Modelos (2×2 factorial)**:
- Representação: TF-IDF vs BERTimbau
- Regressor: Random Forest vs XGBoost

**Alertas**: R_i = preço_observado / preço_predito > τ (limiar calibrado)

**Explicabilidade**: SHAP por alerta (auditável por Lei 14.133/2021)

## 📂 Estrutura de Outputs

```
data/
  raw/                      # Dados brutos JSONL.gz
  interim/                  # Preprocessamento intermediário
  processed/                # Features finais + vetores
  
models/
  baseline_catmat.pkl       # Modelo baseline
  rf_tfidf.pkl / rf_bert.pkl
  xgb_tfidf.pkl / xgb_bert.pkl
  *_metrics.json            # Métricas de avaliação
  
reports/
  *_alerts.csv              # Alertas gerados (severidade + metadata)
  *_alerts_explained.csv    # Alertas + explicações SHAP
  *_thresholds.json         # Thresholds calibrados (P90/P95/P99)
  model_comparison.md       # Relatório comparativo
  figures/                  # Gráficos de performance
  pipeline_run_*.json       # Logs de execução Prefect
```

## 🛠️ Tecnologias

- **NLP**: spaCy (pt_core_news_sm), sentence-transformers (BERTimbau)
- **ML**: scikit-learn (TF-IDF, Random Forest), XGBoost, SHAP
- **Database**: PostgreSQL + SQLAlchemy ORM
- **Workflow**: Prefect (orquestração)
- **Testing**: pytest

## ⚠️ Limitações Conhecidas

1. **Dados ausentes**: `num_participantes` (proxy de competitividade) não disponível na API Compras.gov.br
2. **Escopo CATMAT**: Apenas material de escritório (75xx) — outras categorias não testadas
3. **Cobertura temporal**: 12 meses (05/2025-04/2026) podem não capturar sazonalidade completa
4. **Missing CATMAT**: ~15-20% dos itens sem código CATMAT válido (baseline não aplicável)
5. **Ground truth**: Sem labels de irregularidade confirmada (TCU/CGU) para validação externa

Ver `reports/model_comparison.md` seção 7 para detalhes.

## 📚 Documentação Adicional

- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)**: 📌 **LEIA PRIMEIRO** - Sumário completo do projeto
- **[PIPELINE.md](PIPELINE.md)**: Detalhes da ingestão de dados, achados críticos, decisões técnicas
- **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**: Instalação, troubleshooting, handoff para novos desenvolvedores
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: Organização de módulos, fluxo de dados, decisões de design
- **[docs/API_USAGE.md](docs/API_USAGE.md)**: Exemplos de consultas SQL para alertas, exportação TCU/CGU
- **[references/schema.md](references/schema.md)**: Schema PostgreSQL completo
- **[reports/model_comparison.md](reports/model_comparison.md)**: Análise fatorial completa (template)

## 🎓 Referências Acadêmicas

- Paper base: "Estimação de Preços de Referência e Detecção de Sobrepreço em Compras Públicas" (USP, 2024)
- Lei 14.133/2021: Nova Lei de Licitações e Contratos
- SHAP: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
- BERTimbau: Souza et al. (2020) - "BERTimbau: Pretrained BERT Models for Brazilian Portuguese"

## 📧 Contato

Para questões acadêmicas, ver `RP_II (6).pdf` para informações do orientador.
