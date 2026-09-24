#!/usr/bin/env bash
# Encadeia o pre-processamento completo sobre TODAS as particoes brutas.
# Cada etapa aborta a cadeia em caso de falha (set -e).
set -euo pipefail

cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "########## 1/4 SANITIZACAO LEXICA  $(date +%T)"
$PY scripts/run_sanitization.py \
    --input-dir data/raw/compras_itens_contratacao \
    --output-file data/interim/items_sanitized.jsonl.gz

echo "########## 2/4 EXTRACAO DE ENTIDADES  $(date +%T)"
$PY scripts/run_entity_extraction.py \
    --input data/interim/items_sanitized.jsonl.gz \
    --output data/interim/items_entities.jsonl.gz

echo "########## 3/4 UNIDADES + DEFLACAO  $(date +%T)"
$PY scripts/run_normalization.py \
    --input data/interim/items_entities.jsonl.gz \
    --output data/interim/items_normalized.jsonl.gz

echo "########## 4/4 ENGENHARIA DE ATRIBUTOS  $(date +%T)"
$PY scripts/run_feature_engineering.py \
    --input data/interim/items_normalized.jsonl.gz \
    --output data/processed/features.jsonl.gz \
    --skip-db

echo "########## CONCLUIDO  $(date +%T)"
