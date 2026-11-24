#!/usr/bin/env bash
# =============================================================================
# Roda o projeto inteiro, do download dos dados as figuras do relatorio.
#
# Uso (a partir da raiz do projeto, com o ambiente instalado):
#     bash run_all.sh            # experimento completo (TF-IDF e BERTimbau)
#     bash run_all.sh --rapido   # pula o BERTimbau (~20 min a menos em CPU)
#
# Cada etapa pode ser rodada sozinha; os comandos estao listados abaixo.
# Downloads e treinos ja concluidos sao reaproveitados, entao rodar de novo
# depois de uma interrupcao continua de onde parou.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-.venv/bin/python}"
RAPIDO=0
[[ "${1:-}" == "--rapido" ]] && RAPIDO=1

etapa() { echo; echo "=================== $1  ($(date +%H:%M:%S))"; }

# -----------------------------------------------------------------------------
etapa "1/6 COLETA DOS DADOS (Compras.gov.br, CATMAT e IPCA)"
$PY -m scripts.download_ipca
$PY -m scripts.download_compras_catalogo
$PY -m scripts.download_compras_itens --meses 12 --ate 2026-04

# -----------------------------------------------------------------------------
etapa "2/6 PRE-PROCESSAMENTO (limpeza, atributos, unidade, inflacao, features)"
PY="$PY" bash scripts/run_full_preprocessing.sh

# -----------------------------------------------------------------------------
etapa "3/6 ANALISE EXPLORATORIA"
$PY scripts/run_eda.py
$PY scripts/build_anomaly_triage.py --limiar 10000
$PY scripts/build_pair_sample.py

# -----------------------------------------------------------------------------
etapa "4/6 MODELAGEM"
if [[ $RAPIDO -eq 1 ]]; then
    MODELOS="baselines,rf_tfidf,xgb_tfidf,xgb_tfidf_mae,xgb_tfidf_attr,xgb_tfidf_attr_mae,xgb_attr,xgb_attr_mae"
    MODELOS_WINSOR="baselines,rf_tfidf"
else
    $PY scripts/run_bert_vectorization.py --partition all --threads 8
    MODELOS="all"
    MODELOS_WINSOR="baselines,rf_bert,xgb_bert,xgb_bert_mae"
fi
$PY scripts/run_experiment.py --reuse-vectors --models "$MODELOS" --tag final

# Analise de sensibilidade: winsorizacao do alvo de treino
$PY scripts/run_experiment.py --reuse-vectors --winsorize --skip-alerts \
    --models "$MODELOS_WINSOR" --tag final_winsor

# -----------------------------------------------------------------------------
etapa "5/6 EXPLICACOES SHAP DOS ALERTAS"
# O run_experiment gera alertas so para o melhor modelo (hoje o XGBoost com
# atributos). Para comparar as explicacoes antes e depois dos atributos, os
# alertas do modelo original sao gerados aqui.
for MODELO in xgb_tfidf_mae xgb_tfidf_attr_mae; do
    $PY scripts/gerar_alertas.py --model "$MODELO" --tag final
    $PY scripts/run_shap_explanations.py --model "$MODELO" --tag final \
        --min-price 1 --max-price 500 --top-n 20 --suffix representativos \
        --agrupar-texto
done
$PY scripts/importancia_shap.py --model xgb_tfidf_attr_mae --tag final

# -----------------------------------------------------------------------------
etapa "6/6 FIGURAS"
$PY scripts/make_figures.py

etapa "CONCLUIDO -- resultados em reports/ e figuras em reports/figuras/"
