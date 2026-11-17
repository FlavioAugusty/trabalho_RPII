# Guia de Deployment e Handoff

## Pré-requisitos do Sistema

### Software Necessário

```bash
# Python 3.11+ (recomendado 3.11.9)
python --version  # >= 3.11.0

# PostgreSQL 14+ (para produção)
psql --version  # >= 14.0

# Git (para versionamento)
git --version

# Opcional: GPU para BERT (10x+ mais rápido)
nvidia-smi  # Verificar CUDA disponível
```

### Recursos de Hardware

**Mínimo** (desenvolvimento):
- CPU: 4 cores
- RAM: 8 GB
- Disco: 20 GB livres
- GPU: Não necessária (CPU ok para prototipação)

**Recomendado** (produção):
- CPU: 8+ cores
- RAM: 16 GB
- Disco: 50 GB livres (para 12+ meses de dados)
- GPU: CUDA-enabled (opcional, acelera BERT 10x+)

**Tempo de execução** (pipeline completo, CPU):
- Download: ~30min (depende da rede)
- Preprocessamento: ~20min
- Vectorização: ~20min (TF-IDF ~1min, BERT ~15min)
- Treinamento: ~10min (RF ~5min, XGBoost ~5min)
- Alertas + SHAP: ~5min
- **Total**: ~1h30min

## Instalação Step-by-Step

### 1. Clonar Repositório

```bash
git clone <repo-url>
cd SobreprecoPublico

# Verificar estrutura
ls -la  # Deve ver: data/, src/, scripts/, notebooks/, etc.
```

### 2. Configurar Ambiente Python

```bash
# Opção A: venv (built-in)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Opção B: conda (alternativa)
conda create -n sobreprecpub python=3.11
conda activate sobreprecopub

# Instalar dependências
pip install -r requirements.txt

# Baixar modelo spaCy
python -m spacy download pt_core_news_sm

# Verificar instalação
python -c "import spacy, sklearn, xgboost, transformers; print('✓ OK')"
```

### 3. Configurar PostgreSQL

```bash
# Criar banco de dados
createdb sobrepreco_public

# Ou via psql
psql -c "CREATE DATABASE sobrepreco_public;"

# Criar arquivo .env
cp .env.example .env

# Editar .env com suas credenciais
nano .env
```

**Conteúdo do .env**:
```bash
DATABASE_URL=postgresql://user:password@localhost:5432/sobrepreco_public
```

**Inicializar schema**:
```bash
python scripts/init_database.py

# Verificar tabelas criadas
psql $DATABASE_URL -c "\dt"
# Deve listar: ipca_index, agencies, catmat, items, predictions, alerts
```

### 4. Validar Configuração

```bash
# Teste rápido de cada componente
python -c "from src.database import SessionLocal; print('✓ Database OK')"
python -c "import spacy; nlp=spacy.load('pt_core_news_sm'); print('✓ spaCy OK')"
python -c "from sentence_transformers import SentenceTransformer; print('✓ BERT OK')"
```

## Primeira Execução

### Opção 1: Pipeline Automatizado (RECOMENDADO)

```bash
# Full rebuild (download + preprocess + train + alerts)
python src/workflows/pipeline.py --mode full

# Acompanhar logs em tempo real
# Prefect imprime stdout de cada task

# Verificar outputs
ls reports/  # Deve ter *_alerts.csv, *_thresholds.json
ls models/   # Deve ter *.pkl, *_metrics.json
```

**Se algo der errado**:
- Pipeline é idempotente: re-executar pula tasks já completas
- Logs de erro são printados imediatamente
- Executar manualmente o script que falhou (ver Opção 2)

### Opção 2: Scripts Individuais (Debug)

```bash
# 1. Download
python scripts/download_ipca.py
python scripts/download_compras_catalogo.py
python scripts/download_compras_itens.py --meses 12 --ate 2026-04

# 2. Preprocessamento
python scripts/run_sanitization.py
python scripts/run_entity_extraction.py
python scripts/run_normalization.py

# 3. Features
python scripts/run_feature_engineering.py

# 4. Vectorização
python src/features/vectorize_tfidf.py
python src/features/vectorize_bert.py

# 5. Modelos
python src/models/baseline_catmat.py
python src/models/train_random_forest.py
python src/models/train_xgboost.py

# 6. Alertas
python src/models/generate_alerts.py --model xgb_bert

# 7. SHAP
python src/models/explain_shap.py \
    --alerts reports/xgb_bert_alerts.csv \
    --model models/xgb_bert.pkl \
    --output reports/xgb_bert_alerts_explained.csv
```

### Verificar Resultados

```bash
# Gerar relatório executivo
python scripts/generate_executive_report.py --all-models

# Abrir notebook de análise
jupyter notebook notebooks/03_model_comparison.ipynb

# Consultar alertas no banco
psql $DATABASE_URL -c "
    SELECT COUNT(*) AS total, severity
    FROM alerts
    WHERE model_name = 'xgb_bert'
    GROUP BY severity;
"
```

## Atualização Mensal (Produção)

### Agendamento com Cron

```bash
# Editar crontab
crontab -e

# Adicionar job mensal (dia 5 de cada mês, 2am)
0 2 5 * * cd /path/to/SobreprecoPublico && python src/workflows/pipeline.py --mode incremental >> logs/pipeline.log 2>&1
```

### Agendamento com Prefect Server (Avançado)

```bash
# Iniciar Prefect server (terminal 1)
prefect server start

# Registrar flow (terminal 2)
python -c "
from src.workflows.pipeline import incremental_update_flow
from prefect.deployments import Deployment

deployment = Deployment.build_from_flow(
    flow=incremental_update_flow,
    name='monthly-update',
    schedule='0 2 5 * *',  # Cron syntax
    work_queue_name='default'
)
deployment.apply()
"

# Iniciar agent
prefect agent start -q default
```

**Dashboard**: http://localhost:4200 (ver execuções, logs, reruns)

## Troubleshooting

### Problema: "No module named 'src'"

```bash
# Adicionar src/ ao PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Ou instalar em modo editable
pip install -e .
```

### Problema: "ConnectionRefusedError: PostgreSQL"

```bash
# Verificar se PostgreSQL está rodando
systemctl status postgresql  # Linux
brew services list  # macOS

# Testar conexão manual
psql $DATABASE_URL -c "SELECT 1;"
```

### Problema: "BERT vectorization muito lento"

```bash
# Verificar se CUDA está disponível
python -c "import torch; print(torch.cuda.is_available())"

# Se False, instalar PyTorch com CUDA
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Problema: "OutOfMemoryError no XGBoost"

```bash
# Reduzir batch size ou usar subsample
# Editar src/models/train_xgboost.py:
subsample=0.5  # Usar apenas 50% dos dados por árvore
```

### Problema: "Meses vazios no download"

```bash
# Relógio do sistema dessincronizado (ver PIPELINE.md seção 5b)
# Forçar último mês manualmente
python scripts/download_compras_itens.py --meses 12 --ate 2026-04
```

## Monitoramento em Produção

### Logs Recomendados

```bash
# Criar diretório de logs
mkdir -p logs

# Redirecionar stdout/stderr
python src/workflows/pipeline.py --mode incremental \
    > logs/pipeline_$(date +%Y%m%d_%H%M%S).log 2>&1
```

### Alertas de Falha (Email/Slack)

```python
# Em src/workflows/pipeline.py, adicionar handler:
from prefect.blocks.notifications import SlackWebhook

@flow(on_failure=[SlackWebhook.load("slack-alerts")])
def overpricing_pipeline(...):
    ...
```

### Métricas a Monitorar

1. **Taxa de alertas**: Se subir >50% mês-a-mês, investigar
2. **Coverage CATMAT**: % de itens com CATMAT válido (baseline)
3. **MAE drift**: Se MAE aumentar >10% no val set, retreinar
4. **Latência**: Pipeline completo deve terminar em <2h

## Backup e Disaster Recovery

### Backup do Banco

```bash
# Dump diário
pg_dump $DATABASE_URL > backups/sobrepreco_$(date +%Y%m%d).sql

# Compactar
gzip backups/sobrepreco_$(date +%Y%m%d).sql

# Manter últimos 30 dias
find backups/ -name "*.sql.gz" -mtime +30 -delete
```

### Backup de Modelos

```bash
# Versionar modelos treinados com git-lfs
git lfs track "models/*.pkl"
git add models/*.pkl
git commit -m "Model checkpoint: $(date +%Y-%m)"
git push
```

### Restore

```bash
# Database
psql $DATABASE_URL < backups/sobrepreco_20260906.sql

# Modelos
git checkout <commit-hash> -- models/
```

## Handoff para Novo Desenvolvedor

### Checklist de Onboarding

- [ ] Ler `README.md` (overview)
- [ ] Ler `PIPELINE.md` (decisões de ingestão)
- [ ] Ler `docs/ARCHITECTURE.md` (design do sistema)
- [ ] Executar pipeline completo localmente (validar ambiente)
- [ ] Abrir `notebooks/03_model_comparison.ipynb` (entender resultados)
- [ ] Consultar alertas no banco (ver `docs/API_USAGE.md`)
- [ ] Modificar um script (ex: adicionar feature) e re-executar
- [ ] Ler paper original (`RP_II (6).pdf`) para contexto acadêmico

### Arquivos Críticos

**Não mexer sem entender**:
- `src/jsonl_store.py`: Protocolo `.done` (idempotência)
- `src/database.py`: Schema ORM (mudanças requerem migration)
- `src/preprocessing/units.py`: Regexes de unidades (frágil)

**Seguro para modificar**:
- `scripts/*.py`: Scripts individuais (isolados)
- `notebooks/*.ipynb`: Exploratório (não afeta produção)
- `reports/`: Outputs (regeneráveis)

### Padrões de Código

```python
# Sempre usar type hints
def train_model(X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
    ...

# Docstrings em inglês (padrão Google)
def load_features(path: Path) -> pd.DataFrame:
    """Load features from JSONL file.
    
    Args:
        path: Path to .jsonl.gz file
        
    Returns:
        DataFrame with columns: tokens_limpos, catmat, quantidade, ...
    """
    ...

# Logging em vez de print() em produção
import logging
logger = logging.getLogger(__name__)
logger.info("Processing 1000 items...")
```

## Contato e Suporte

**Autor original**: [Nome] (email@example.com)  
**Orientador acadêmico**: Ver `RP_II (6).pdf`  
**Issues**: [GitHub Issues URL]  
**Documentação externa**:
- APIs: https://dadosabertos.compras.gov.br/swagger-ui/index.html
- SHAP: https://shap.readthedocs.io/
- Prefect: https://docs.prefect.io/

---

**Última atualização**: 2026-09-06  
**Versão**: 1.0.0 (MVP completo)
