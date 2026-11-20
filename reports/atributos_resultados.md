# Atributos explicáveis: resultados

Dados baixados novamente em 20/11/2026 (mesma janela de 05/2025 a 04/2026, com 105.635 itens). O ambiente foi Python 3.13. Todos os modelos foram rodados nos mesmos dados, então a comparação antes/depois é direta. Para reproduzir: `PY=.venv/Scripts/python bash scripts/run_atributos.sh`.

## Erro de estimação (log do preço)

| Modelo | MAE val | RMSE val | MAE teste | RMSE teste |
|---|---|---|---|---|
| **XGBoost + TF-IDF + atributos (L1)** | **0,4068** | 0,7186 | **0,4402** | 0,8614 |
| XGBoost só atributos, sem texto (L1) | 0,4155 | 0,7275 | 0,4580 | 0,8978 |
| XGBoost + TF-IDF + atributos (L2) | 0,4285 | **0,6939** | 0,4527 | **0,7939** |
| Mediana por família (IQR) | 0,5637 | 0,9692 | 0,5887 | 1,1335 |
| XGBoost + TF-IDF (L1), modelo do relatório | 0,5765 | 0,9466 | 0,5879 | 1,0633 |
| XGBoost + TF-IDF (L2) | 0,6224 | 0,9246 | 0,6264 | 0,9884 |
| Ridge + TF-IDF | 0,6293 | 0,9328 | 0,6443 | 1,0577 |
| Mediana por classe CATMAT | 0,9737 | 1,3204 | 1,0575 | 1,5090 |

O melhor modelo reduz o MAE de validação em 29% frente ao modelo do relatório e em 28% frente à mediana por família. Ele vence a mediana por família tanto em MAE quanto em RMSE, no teste e na validação.

## De onde vem o ganho (ablação, XGBoost só atributos, L1)

| Configuração | MAE val | MAE teste |
|---|---|---|
| Todos os atributos | 0,4155 | 0,4580 |
| Sem embalagem/unidade | 0,5480 | 0,5729 |
| Sem preço típico do item/família | 0,4694 | 0,5160 |
| Sem especificação CATMAT | 0,4232 | 0,4701 |
| Sem contexto da compra (UF, ME/EPP...) | 0,4238 | 0,4600 |
| Só os 5 atributos originais | 0,6537 | 0,6890 |

A maior contribuição vem de informar ao modelo quantos itens há na embalagem. O preço-alvo já era dividido por esse fator, mas o modelo original não recebia o fator e precisava adivinhá-lo pelo texto.

## Quanto da explicação vem do texto (média do |SHAP| em 2.000 itens do teste)

| Modelo | Parcela do texto (n-gramas) | Top 3 atributos |
|---|---|---|
| Modelo do relatório | **76,9%** | texto, classe CATMAT, quantidade |
| TF-IDF + atributos | **19,3%** | preço típico do item (30,7%), itens por embalagem (24,3%), texto |
| Só atributos | **0%** | preço típico do item (33,9%), itens por embalagem (26,9%), quantidade (14,0%) |

Figuras: `reports/figuras/fig_shap_atributos*.png` (com atributos) e `fig_shap_antes_agrupado.png` (modelo do relatório, com os n-gramas somados).

## Cuidados

- O **preço típico** é calculado só no treino. Dentro do treino ele é calculado fora da dobra (GroupKFold por contratação), para o item nunca ver o próprio preço.
- O **preço estimado** e o **fornecedor** ficaram de fora de propósito, porque vazariam a resposta.
- Os códigos de família e de órgão entram como números, mas sem leitura direta. Na figura eles aparecem só pelo nome.
