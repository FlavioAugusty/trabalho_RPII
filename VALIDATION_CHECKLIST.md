# ✅ Checklist de Validação Pós-Implementação

Este documento guia a validação do sistema. Use para confirmar que todos os componentes estão funcionando corretamente.

> **Estado em 2026-09-23.** As caixas marcadas abaixo foram verificadas em
> execução real sobre os 104.387 itens. Duas correções de instalação que este
> checklist não previa e que são necessárias para reproduzir o ambiente:
>
> 1. `python -m spacy download pt_core_news_sm` **falha** (resolve para uma URL
>    inválida). Instalar pela URL direta da release:
>    `pip install https://github.com/explosion/spacy-models/releases/download/pt_core_news_sm-3.7.0/pt_core_news_sm-3.7.0-py3-none-any.whl`
> 2. `sentence-transformers==2.2.2` importa `cached_download`, removido em
>    `huggingface_hub>=0.26`. É preciso fixar `huggingface_hub==0.19.4`.
>
> PostgreSQL **não** é necessário para reproduzir os resultados: o pipeline roda
> sobre arquivos e a carga no banco é opcional (`--skip-db`).

---

## 📋 Fase 1: Validação de Ambiente

### Dependências

- [x] Python 3.11+ instalado e funcional
- [ ] PostgreSQL 14+ rodando *(opcional — não exercitado)*
- [x] `requirements.txt` instalado sem erros *(com os dois ajustes da nota acima)*
- [x] spaCy model `pt_core_news_sm` baixado *(via URL direta)*
- [x] BERT model `neuralmind/bert-base-portuguese-cased` acessível
      *(atenção: não é um modelo sentence-transformers; a biblioteca monta
      mean pooling automaticamente e emite aviso)*

**Comandos de verificação**:
```bash
python --version
psql --version
pip list | grep -E "spacy|transformers|xgboost|prefect"
python -m spacy validate
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('neuralmind/bert-base-portuguese-cased')"
```

### Database

- [ ] Arquivo `.env` criado com `DATABASE_URL` correto
- [ ] Banco de dados criado (`sobrepreco_public`)
- [ ] Schema inicializado (`scripts/init_database.py` executado)
- [ ] 7 tabelas presentes: `ipca_index`, `agencies`, `catmat`, `items`, `predictions`, `alerts`, `alembic_version`

**Comandos de verificação**:
```bash
psql $DATABASE_URL -c "\dt"
psql $DATABASE_URL -c "SELECT COUNT(*) FROM ipca_index;"  # Deve ter registros após download
```

---

## 📋 Fase 2: Validação de Ingestão

### Download IPCA

- [x] Script `scripts/download_ipca.py` executado sem erros
- [x] Arquivo `data/raw/ipca/serie_completa.csv` existe
      *(**correção**: o downloader grava CSV nativo do BCB com esse nome, não
      `ipca.jsonl.gz`; e não há marcador `.done` para esta fonte)*
- [x] Arquivo contém 559 observações mensais (série desde 01/1980)

**Comandos de verificação**:
```bash
python scripts/download_ipca.py
zcat data/raw/ipca/ipca.jsonl.gz | wc -l  # Deve ser >100
```

### Download Catálogo

- [x] Script `scripts/download_compras_catalogo.py` executado
- [x] Arquivos em `data/raw/compras_catalogo/` existem (7 fontes)
- [x] Marcadores `.done` existem para todos
- [x] Catálogo CATMAT presente
      *(**correção**: o arquivo de unidades chama-se
      `unidade_fornecimento_completo.jsonl.gz`, não `unidades_fornecimento.jsonl.gz`)*

**Comandos de verificação**:
```bash
python scripts/download_compras_catalogo.py
ls data/raw/compras_catalogo/*.done  # Deve listar vários .done
zcat data/raw/compras_catalogo/catmat_item_*.jsonl.gz | wc -l
```

### Download Itens de Contratação

- [x] Script `scripts/download_compras_itens.py` executado com `--meses 12 --ate 2026-04`
- [x] 48 partições em `data/raw/compras_itens_contratacao/` (4 classes × 12 meses)
- [x] Todas as 48 partições têm marcador `.done`
- [x] Total de registros: **104.387**

**Comandos de verificação** (os arquivos ficam em subdiretórios por classe,
`classe_7510/2025-05.jsonl.gz`, por isso a busca é recursiva):
```bash
python scripts/download_compras_itens.py --meses 12 --ate 2026-04
ls data/raw/compras_itens_contratacao/*/*.done | wc -l   # 48
zcat data/raw/compras_itens_contratacao/*/*.jsonl.gz | wc -l  # 104387
```

**❌ Se alguma partição falhar**:
```bash
# Remover .done da partição com erro
rm data/raw/compras_itens_contratacao/7510_2025-05.jsonl.gz.done
# Re-executar (vai rebaixar só essa partição)
python scripts/download_compras_itens.py --meses 12 --ate 2026-04
```

---

## 📋 Fase 3: Validação de Preprocessamento

### Sanitização

- [ ] Script `scripts/run_sanitization.py` executado
- [ ] Arquivo `data/interim/items_sanitized.jsonl.gz` existe
- [ ] Registros têm campo `tokens_limpos` (lista de strings)
- [ ] Registros têm campo `tokens_lemmatizados` (lista de strings)

**Comandos de verificação**:
```bash
python scripts/run_sanitization.py
zcat data/interim/items_sanitized.jsonl.gz | head -1 | jq '.tokens_limpos'
```

### Extração de Entidades

- [ ] Script `scripts/run_entity_extraction.py` executado
- [ ] Arquivo `data/interim/items_entities.jsonl.gz` existe
- [ ] Registros têm campo `substantivo_canonico` (string)
- [ ] Registros têm campo `especificacao_tecnica` (dict com unidades)

**Comandos de verificação**:
```bash
python scripts/run_entity_extraction.py
zcat data/interim/items_entities.jsonl.gz | head -1 | jq '.substantivo_canonico'
```

### Normalização + Deflação

- [ ] Script `scripts/run_normalization.py` executado
- [ ] Arquivo `data/interim/items_normalized.jsonl.gz` existe
- [ ] Registros têm `unidade_normalizada` (string padrão: 'UN', 'CAIXA', etc.)
- [ ] Registros têm `quantidade_normalizada` (float)
- [ ] Registros têm `valor_unitario_normalizado` (deflacionado)

**Comandos de verificação**:
```bash
python scripts/run_normalization.py
zcat data/interim/items_normalized.jsonl.gz | head -1 | jq '{unidade_normalizada, quantidade_normalizada, valor_unitario_normalizado}'
```

---

## 📋 Fase 4: Validação de Features

### Feature Engineering

- [ ] Script `scripts/run_feature_engineering.py` executado
- [ ] Arquivo `data/processed/features.jsonl.gz` existe
- [ ] Registros têm `split` ('train', 'val', 'test')
- [ ] Train: ~65-70%, Val: ~15-20%, Test: ~10-15%
- [ ] PostgreSQL table `items` populada

**Comandos de verificação**:
```bash
python scripts/run_feature_engineering.py
zcat data/processed/features.jsonl.gz | jq -r '.split' | sort | uniq -c
psql $DATABASE_URL -c "SELECT split, COUNT(*) FROM items GROUP BY split;"
```

### Vetorização TF-IDF

- [ ] Script `src/features/vectorize_tfidf.py` executado
- [ ] Arquivos `data/processed/tfidf_*.npz` existem (train, val, test)
- [ ] Arquivo `data/processed/tfidf_vectorizer.pkl` existe (fitted vectorizer)
- [ ] Vetores têm shape (~N, 10000) - 10k features

**Comandos de verificação**:
```bash
python src/features/vectorize_tfidf.py
python -c "import numpy as np; X = np.load('data/processed/tfidf_train.npz'); print(X['data'].shape)"
```

### Vetorização BERTimbau

- [ ] Script `src/features/vectorize_bert.py` executado
- [ ] Arquivos `data/processed/bert_*.npy` existem (train, val, test)
- [ ] Vetores têm shape (~N, 768) - 768-dim embeddings

**Comandos de verificação**:
```bash
python src/features/vectorize_bert.py
python -c "import numpy as np; X = np.load('data/processed/bert_train.npy'); print(X.shape)"
```

---

## 📋 Fase 5: Validação de Modelos

### Baseline CATMAT

- [ ] Script `src/models/baseline_catmat.py` executado
- [ ] Arquivo `models/baseline_catmat.pkl` existe
- [ ] Arquivo `models/baseline_catmat_metrics.json` existe
- [ ] Métricas incluem: `mae_log`, `rmse_log`, `coverage`

**Comandos de verificação**:
```bash
python src/models/baseline_catmat.py
cat models/baseline_catmat_metrics.json | jq '{mae_log, rmse_log, coverage}'
```

### Random Forest

- [ ] Script `src/models/train_random_forest.py` executado
- [ ] Arquivos `models/rf_tfidf.pkl` e `models/rf_bert.pkl` existem
- [ ] Arquivo `models/rf_metrics.json` existe
- [ ] Métricas incluem: `rf_tfidf_test`, `rf_bert_test`

**Comandos de verificação**:
```bash
python src/models/train_random_forest.py
cat models/rf_metrics.json | jq '.rf_tfidf_test.mae_log, .rf_bert_test.mae_log'
```

### XGBoost

- [ ] Script `src/models/train_xgboost.py` executado
- [ ] Arquivos `models/xgb_tfidf.pkl` e `models/xgb_bert.pkl` existem
- [ ] Arquivo `models/xgb_metrics.json` existe
- [ ] XGBoost MAE < Random Forest MAE (geralmente)

**Comandos de verificação**:
```bash
python src/models/train_xgboost.py
cat models/xgb_metrics.json | jq '.xgb_bert_test.mae_log'
```

---

## 📋 Fase 6: Validação de Alertas

### Geração de Alertas

- [ ] Script `src/models/generate_alerts.py --model xgb_bert` executado
- [ ] Arquivo `reports/xgb_bert_alerts.csv` existe
- [ ] Arquivo `reports/xgb_bert_thresholds.json` existe
- [ ] Alertas têm colunas: `item_id`, `severity`, `price_ratio`, etc.
- [ ] Severidade distribuída em 3 níveis: moderate, high, critical

**Comandos de verificação**:
```bash
python src/models/generate_alerts.py --model xgb_bert
wc -l reports/xgb_bert_alerts.csv  # >1 (header + alertas)
cat reports/xgb_bert_alerts.csv | cut -d',' -f<severity_col> | sort | uniq -c
```

### Explicações SHAP

- [ ] Script `src/models/explain_shap.py` executado
- [ ] Arquivo `reports/xgb_bert_alerts_explained.csv` existe
- [ ] Arquivo `reports/xgb_bert_explanations.json` existe
- [ ] Explicações têm `top_positive_features` e `top_negative_features`
- [ ] Textos em português (`human_readable_pt`)

**Comandos de verificação**:
```bash
python src/models/explain_shap.py \
    --alerts reports/xgb_bert_alerts.csv \
    --model models/xgb_bert.pkl \
    --output reports/xgb_bert_alerts_explained.csv

cat reports/xgb_bert_explanations.json | jq '.[0].human_readable_pt'
```

---

## 📋 Fase 7: Validação de Automação

### Workflow Prefect

- [ ] Script `src/workflows/pipeline.py --mode full` executado
- [ ] Todas as 15 tasks completadas sem erro
- [ ] Arquivo `reports/pipeline_run_*.json` existe (execution summary)
- [ ] Log não tem exceções/tracebacks

**Comandos de verificação**:
```bash
python src/workflows/pipeline.py --mode full 2>&1 | tee logs/full_run.log
cat reports/pipeline_run_*.json | jq '.status'  # Deve ser "success"
grep -i "error\|exception" logs/full_run.log  # Não deve retornar nada
```

### Idempotência

- [ ] Re-executar `python src/workflows/pipeline.py --mode incremental`
- [ ] Todas as partições já baixadas são puladas
- [ ] Modelos existentes não são re-treinados desnecessariamente
- [ ] Tempo de execução < 10min (sem re-download/re-train)

**Comandos de verificação**:
```bash
time python src/workflows/pipeline.py --mode incremental
# Deve ser rápido se já foi executado antes
```

---

## 📋 Fase 8: Validação de Documentação

### README

- [ ] `README.md` atualizado com status 100%
- [ ] Quick Start tem comandos corretos
- [ ] Limitações documentadas
- [ ] Referências completas

### Documentos Técnicos

- [ ] `PROJECT_SUMMARY.md` existe e está completo
- [ ] `docs/ARCHITECTURE.md` existe
- [ ] `docs/API_USAGE.md` existe com exemplos de queries
- [ ] `docs/DEPLOYMENT.md` existe com troubleshooting

### Notebooks

- [ ] `notebooks/03_model_comparison.ipynb` executa sem erros
- [ ] Gráficos são gerados em `reports/figures/`
- [ ] Relatório `reports/model_comparison.md` preenchido

**Comandos de verificação**:
```bash
jupyter nbconvert --to notebook --execute notebooks/03_model_comparison.ipynb
ls reports/figures/*.png  # Deve listar gráficos
```

---

## 📋 Fase 9: Validação de Queries SQL

### Alertas no Banco

- [ ] Table `alerts` populada
- [ ] Query de top 10 alertas críticos retorna resultados
- [ ] Join com `items` funciona (metadata completa)
- [ ] JSONB `shap_explanation` é consultável

**Comandos de verificação**:
```bash
psql $DATABASE_URL -c "SELECT COUNT(*) FROM alerts;"
psql $DATABASE_URL -c "
    SELECT a.id, i.descricao_detalhada, a.price_ratio, a.severity
    FROM alerts a
    JOIN items i ON a.item_id = i.id
    WHERE a.severity = 'critical'
    ORDER BY a.price_ratio DESC
    LIMIT 10;
"
```

### Agregações

- [ ] Alertas por CATMAT (GROUP BY)
- [ ] Alertas por órgão (JOIN com `agencies`)
- [ ] Evolução temporal (DATE_TRUNC)

**Comandos de verificação**: Ver exemplos em `docs/API_USAGE.md`

---

## 📋 Fase 10: Relatório Executivo

### Geração do Relatório

- [ ] Script `scripts/generate_executive_report.py` executado
- [ ] Relatório impresso com estatísticas corretas
- [ ] Arquivo `reports/executive_summary.json` gerado

**Comandos de verificação**:
```bash
python scripts/generate_executive_report.py --all-models
cat reports/executive_summary.json | jq '.models[] | {model, total_alerts}'
```

---

## 🎯 Critérios de Aceitação Final

### Critérios Técnicos

- [ ] Pipeline completo executa sem intervenção manual
- [ ] Todos os 5 modelos treinados (baseline + 4 ML)
- [ ] Alertas gerados para test set (~5-10% de items)
- [ ] SHAP explicações em português legíveis
- [ ] PostgreSQL com dados consistentes (referential integrity)

### Critérios de Performance

- [ ] Pipeline completo < 2h (CPU) ou < 30min (GPU)
- [ ] MAE dos modelos ML < MAE do baseline
- [ ] Coverage de CATMAT > 75% (baseline aplicável)
- [ ] Vetorização BERT < 20min (CPU aceitável para prototipação)

### Critérios de Documentação

- [ ] README tem quick start funcional
- [ ] DEPLOYMENT.md tem troubleshooting de problemas comuns
- [ ] ARCHITECTURE.md explica decisões de design
- [ ] API_USAGE.md tem 5+ exemplos de queries úteis
- [ ] Notebook `03_model_comparison.ipynb` executa e gera figuras

### Critérios de Reprodutibilidade

- [ ] Outro desenvolvedor pode instalar seguindo DEPLOYMENT.md
- [ ] Resultados são determinísticos (mesma seed → mesmos modelos)
- [ ] Dados brutos versionados (ou comandos de re-download documentados)

---

## ❌ Troubleshooting Rápido

### Problema: "ModuleNotFoundError: No module named 'src'"

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
# Ou adicionar ao .bashrc/.zshrc
```

### Problema: "psycopg2.OperationalError: could not connect"

```bash
# Verificar PostgreSQL rodando
sudo systemctl status postgresql
# Verificar DATABASE_URL no .env
cat .env | grep DATABASE_URL
```

### Problema: "Meses vazios no download"

```bash
# Forçar período correto (ver PIPELINE.md §5b)
python scripts/download_compras_itens.py --meses 12 --ate 2026-04 --force
```

### Problema: "BERT vectorization travada"

```bash
# Verificar RAM disponível
free -h  # Linux
# Reduzir batch size se OOM
# Editar src/features/vectorize_bert.py: batch_size=16 → 8
```

---

## ✅ Checklist Resumido (Executivos)

Para validação rápida (skip detalhes):

- [ ] Pipeline `src/workflows/pipeline.py --mode full` completa
- [ ] `reports/xgb_bert_alerts.csv` tem >100 alertas
- [ ] `scripts/generate_executive_report.py` imprime estatísticas
- [ ] `psql $DATABASE_URL -c "SELECT COUNT(*) FROM alerts;"` retorna >0
- [ ] Notebook `03_model_comparison.ipynb` executa

**Se todos ✅**: Sistema pronto para produção 🎉

---

**Última atualização**: 2026-09-06  
**Tempo estimado de validação completa**: ~30min (assumindo pipeline já executado)
