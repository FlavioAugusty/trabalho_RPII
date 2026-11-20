# Sobrepreço Público

Estimação de preços de referência e detecção de sobrepreço em compras públicas,
combinando processamento de linguagem natural (PLN) e modelos de regressão.

O projeto baixa 104.387 itens de material de escritório do Compras.gov.br,
padroniza as descrições, converte as unidades de fornecimento, corrige os preços
pela inflação, treina modelos que estimam o preço esperado de cada item e gera
alertas quando o preço pago fica muito acima do esperado, com uma explicação para
cada alerta.

## Como rodar

```bash
# 1. Ambiente (Python 3.11) — ver observações em requirements.txt
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install https://github.com/explosion/spacy-models/releases/download/pt_core_news_sm-3.7.0/pt_core_news_sm-3.7.0-py3-none-any.whl

# 2. Tudo, do download às figuras
bash run_all.sh            # completo (~1 h em CPU, sem contar o download)
bash run_all.sh --rapido   # sem BERTimbau (~35 min)

# 3. Testes
.venv/bin/python -m pytest tests/
```

## O pipeline

| Etapa | O que faz | Onde está |
|---|---|---|
| 1. Coleta | Baixa itens de contratação, catálogo CATMAT e IPCA | `scripts/download_*.py`, `src/sources/` |
| 2. Limpeza do texto | Padroniza caracteres, corrige ortografia e lematiza | `src/preprocessing/sanitization.py` |
| 3. Atributos | Extrai o produto e características (cor, material, gramatura…) | `src/preprocessing/entities.py` |
| 4. Unidade | Lê o multiplicador do rótulo (`"Caixa 12,00 UN"`) e converte o preço | `src/preprocessing/units.py` |
| 5. Inflação | Corrige todos os preços para abril/2026 pelo IPCA | `src/preprocessing/deflation.py` |
| 6. Features | Monta os atributos e divide os dados por data | `src/features/build_features.py` |
| 7. Análise exploratória | Estatísticas da base e triagem de preços implausíveis | `scripts/run_eda.py`, `scripts/build_anomaly_triage.py` |
| 8. Texto → números | TF-IDF (n-gramas de caractere) e BERTimbau | `src/features/vectorize_*.py` |
| 9. Modelos | 3 baselines + Random Forest e XGBoost | `src/models/`, `scripts/run_experiment.py` |
| 10. Alertas | Razão preço pago / preço esperado, em 3 níveis | `src/models/generate_alerts.py` |
| 11. Explicação | Decomposição SHAP de cada alerta | `src/models/explain_shap.py`, `scripts/run_shap_explanations.py` |
| 12. Figuras | Gráficos do relatório | `scripts/make_figures.py` |

## Estrutura

```
run_all.sh          roda o pipeline inteiro
config.py           caminhos, escopo CATMAT e parâmetros de coleta
src/
  sources/          clientes das APIs (Compras.gov.br, IPCA)
  preprocessing/    limpeza, atributos, unidade e inflação
  features/         montagem das features e vetorização do texto
  models/           baselines, modelos, métricas, alertas e SHAP
scripts/            um script por etapa (chamados pelo run_all.sh)
tests/              testes das etapas de pré-processamento
reports/            resultados (JSON e CSV) e figuras
relatorio/          relatório parcial e final (PDF e LaTeX)
apresentacao/       slides e roteiros
legado/             código e documentos antigos, fora do pipeline atual
```

Os dados (`data/`) e os modelos treinados (`models/`) não ficam no repositório:
são recriados pelo `run_all.sh`.

## Principais resultados

Segunda rodada, com atributos explicáveis (itens por embalagem, preço típico do
item de catálogo, especificação CATMAT e contexto da compra). Todos os modelos
foram treinados na mesma base, baixada em 11/2026. Para reproduzir:
`bash scripts/run_atributos.sh`. Os detalhes estão em `reports/atributos_resultados.md`.

| Modelo | MAE (validação) | RMSE (validação) |
|---|---|---|
| XGBoost + TF-IDF + atributos, perda L1 | **0,407** | 0,719 |
| XGBoost só atributos (sem texto), perda L1 | 0,416 | 0,728 |
| XGBoost + TF-IDF + atributos, perda L2 | 0,429 | **0,694** |
| Mediana por família (regra IQR) | 0,564 | 0,969 |
| XGBoost + TF-IDF, perda L1 (modelo original) | 0,576 | 0,947 |
| Mediana por classe CATMAT (prática atual) | 0,974 | 1,320 |

O melhor modelo reduz o erro em 58,2% frente à prática atual e supera a mediana
por família em MAE e RMSE. A parcela da explicação SHAP que vem de pedaços de
texto cai de 77% para 19%. Os detalhes estão em `relatorio/relatorio_final.pdf`.
