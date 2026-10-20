# Roteiro da apresentação (8–10 min)

Duração-alvo: **~9 min**. Resultados preliminares (slides 8–15): **~5 min** (mínimo exigido: 4).
Divisão sugerida — ajustem livremente. Todos aparecem em vídeo; cada um fala no seu bloco.

| Slides | Bloco | Quem | Tempo | Acumulado |
|---|---|---|---|---|
| 1–4 | Abertura, problema, lacunas, objetivo | Gustavo | 1:45 | 1:45 |
| 5–7 | Correlatos, dados, metodologia | Rafael | 2:00 | 3:45 |
| 8–11 | Resultados: análise exploratória | Flavio | 2:30 | 6:15 |
| 12–13 | Resultados: modelos | Gustavo | 1:30 | 7:45 |
| 14–15 | Resultados: alertas e SHAP | Rafael | 1:00 | 8:45 |
| 16 | Conclusão | Flavio | 0:30 | 9:15 |

---

## Gustavo — slides 1 a 4 (1:45)

**Slide 1 — Título (0:15).** Apresenta o grupo: "Somos Gustavo, Rafael e Flavio, da USP. Nosso trabalho é sobre estimar preços de referência para detectar sobrepreço em compras públicas."

**Slide 2 — Problema (0:35).** A lei exige pesquisa de preços. Para detectar sobrepreço, precisamos de um preço de referência por item. Mostrar o exemplo do pincel atômico: a única diferença no texto são dois-pontos e espaços, mas o preço difere em 95%. Sem padronizar, não dá para comparar.

**Slide 3 — Lacunas (0:30).** Três lacunas: comparação que ignora quantidade, órgão e período; alertas sem justificativa; e a dificuldade de saber se a base é confiável.

**Slide 4 — Objetivo (0:25).** Ler o objetivo geral: demonstrar que PLN + regressão reduz o erro de estimação, medido por MAE e RMSE. Citar rapidamente os objetivos específicos.

## Rafael — slides 5 a 7 (2:00)

**Slide 5 — Correlatos (0:50).** A literatura compara preços dentro do grupo (Silva et al.), detecta anomalias sem supervisão (Araújo et al.), padroniza itens (ICPSet) e mantém bancos de preços (Quanto Custa). Nosso diferencial: estimativa condicional, normalização de unidade, explicabilidade e atuação no planejamento.

**Slide 6 — Dados (0:30).** 104.387 itens do Compras.gov.br, 12 meses, material de escritório, 261 famílias. Partição temporal para evitar vazamento.

**Slide 7 — Metodologia (0:40).** Percorrer o fluxo: sanitização, extração de atributos, normalização da unidade, vetorização com TF-IDF e BERT, regressão com Random Forest e XGBoost, e alertas com SHAP. O alerta dispara quando a razão entre preço observado e predito passa de um limiar.

## Flavio — slides 8 a 11 (2:30) — início dos resultados

**Slide 8 — Unidade (0:40).** Achado central: 29,5% dos itens trazem o multiplicador no rótulo, como "Caixa 12,00 UN". O fator mediano é 50. Sem converter, comparamos o preço de uma caixa com o de uma unidade — o preço mediano cai de R$ 10 para R$ 0,24.

**Slide 9 — Distribuição (0:30).** Preços muito assimétricos: mediana R$ 2,28, média cerca de 4 mil vezes maior. Por isso modelamos o log do preço. A sanitização reduziu o vocabulário em 63,8%.

**Slide 10 — Dispersão (0:35).** Mesmo dentro da mesma família, padronizado e deflacionado, o P95 é 7,3 vezes a mediana. Comparar só com a mediana do grupo trata como anomalia o que pode ser legítimo. Isso justifica a estimativa condicional.

**Slide 11 — Teto (0:45).** Só 0,18% dos itens fecham acima do valor estimado; o desconto mediano é 33,5%. O sobrepreço, se existe, está no planejamento. Sobre confiabilidade: em 38,8% dos itens com preço absurdo, estimado e homologado são idênticos — não dá para chamar de erro de digitação sem olhar o edital.

## Gustavo — slides 12 e 13 (1:30)

**Slide 12 — Modelos (0:45).** Em laranja as baselines, em azul os modelos. O melhor modelo reduz o erro em 40,9% frente à mediana por CATMAT. Mas a mediana por família ficou muito perto — trocar a chave de agrupamento já dá a maior parte do ganho.

**Slide 13 — Métrica (0:45).** Em erro absoluto a mediana por família vence; em erro quadrático o XGBoost vence. Explicação: a mediana é ótima em erro absoluto. Treinando o XGBoost com perda L1, a distância cai de 10,9% para 2,3%. E o TF-IDF superou o BERT.

## Rafael — slides 14 e 15 (1:00)

**Slide 14 — Alertas (0:30).** 630 alertas no teste, 11,3% dos itens, em três severidades. Todos os 17 itens acima de R$ 10 mil são críticos — o topo do ranking precisa de verificação no edital.

**Slide 15 — SHAP (0:30).** Exemplo do papel A4: observado R$ 370, predito R$ 1,76. Laranja são atributos legíveis, cinza são n-gramas de caractere. A explicação é correta, mas difícil para um auditor — vamos construir justificativas só com atributos interpretáveis.

## Flavio — slide 16 (0:30)

**Slide 16 — Conclusão.** Ganho de 40,9% sobre a prática corrente; agrupar pela família certa pesa mais que o modelo; o vencedor depende da métrica; e a base exige verificação documental. Próximos passos: verificar registros no PNCP, rotular os pares, filtro de plausibilidade e justificativas interpretáveis. Agradecer.

---

## Dicas de gravação

- Cronometrem um ensaio: o roteiro dá ~9:15; com pausas fica perto de 10. Se passar, encurtem o slide 5.
- Não mostrar código (exigência da entrega) — os slides só têm figuras e tabelas.
- Cada integrante deve aparecer na câmera no seu bloco (ex.: gravação no Meet/Zoom com câmera ligada e tela compartilhada).
- Se o vídeo for grande demais para anexar, subam no YouTube (não listado) ou Drive e enviem o link.
