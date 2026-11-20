#!/usr/bin/env bash
# =============================================================================
# Experimento "atributos explicaveis": compara o modelo do relatorio com as
# variantes que recebem os atributos do TabularEncoderPlus.
#
# Pressupoe os dados brutos ja baixados (etapa 1 do run_all.sh).
#     bash scripts/run_atributos.sh
# No Windows (venv em .venv/Scripts):
#     PY=.venv/Scripts/python bash scripts/run_atributos.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
export PYTHONIOENCODING=utf-8
TAG="${TAG:-atributos}"

etapa() { echo; echo "=================== $1  ($(date +%H:%M:%S))"; }

if [[ ! -f data/processed/features.jsonl.gz ]]; then
    etapa "PRE-PROCESSAMENTO"
    PY="$PY" bash scripts/run_full_preprocessing.sh
fi

etapa "MODELOS (antes e depois, mesmos dados e mesmo ambiente)"
$PY scripts/run_experiment.py --reuse-vectors --tag "$TAG" \
    --models baselines,xgb_tfidf,xgb_tfidf_mae,xgb_tfidf_attr,xgb_tfidf_attr_mae,xgb_attr,xgb_attr_mae

etapa "SHAP DOS ALERTAS (texto agrupado numa barra)"
for MODELO in xgb_tfidf_mae xgb_tfidf_attr_mae xgb_attr_mae; do
    # Os alertas sao gerados so para o melhor modelo; para os demais, gera aqui.
    $PY scripts/gerar_alertas.py --model "$MODELO" --tag "$TAG"
    $PY scripts/run_shap_explanations.py --model "$MODELO" --tag "$TAG" \
        --min-price 1 --max-price 500 --top-n 20 --suffix representativos \
        --agrupar-texto
done

etapa "CONCLUIDO"
