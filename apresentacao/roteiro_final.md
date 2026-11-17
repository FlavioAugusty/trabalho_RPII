# Roteiro da apresentação final (12 min + 3 min de perguntas)

Arquivo: `slides_final.pdf` (20 slides). Cada integrante fala cerca de 4 minutos.
Ajustem a divisão como preferirem.

| Slides | Bloco | Quem | Tempo | Acumulado |
|---|---|---|---|---|
| 1–4 | Abertura, problema, lacunas, objetivo | Gustavo | 2:15 | 2:15 |
| 5–6 | Fundamentos teóricos | Gustavo | 1:45 | 4:00 |
| 7–9 | Correlatos, dados, metodologia | Rafael | 1:45 | 5:45 |
| 10–13 | Resultados: análise dos dados | Rafael | 2:15 | 8:00 |
| 14–17 | Resultados: modelos, alertas, SHAP | Flavio | 2:15 | 10:15 |
| 18–20 | Discussão e conclusão | Flavio | 1:45 | 12:00 |

---

## Gustavo (4:00)

**1 — Título (0:15).** Apresentar o grupo e o tema: estimar preços de referência para detectar sobrepreço em compras públicas.

**2 — Problema (0:45).** A lei exige pesquisa de preços, e detectar sobrepreço exige saber quanto um item deveria custar. Mostrar o pincel atômico: o texto muda só em dois-pontos e espaços, mas o preço muda 95%. Sem padronizar, não dá para comparar.

**3 — Lacunas (0:40).** Os métodos atuais comparam com o grupo sem considerar quantidade, órgão e data; os alertas não explicam por que foram emitidos; e não sabemos se a base é confiável.

**4 — Objetivo (0:35).** Demonstrar que tratar o texto e usar aprendizado de máquina reduz o erro do preço de referência, medido por MAE e RMSE.

**5 — Transformando texto em números (0:55).** TF-IDF usa pedaços de 3 a 5 letras, então descrições que só diferem em pontuação ficam quase iguais. BERTimbau entende o contexto da frase. Random Forest faz a média de muitas árvores; XGBoost faz cada árvore corrigir a anterior.

**6 — Como medir o erro (0:50).** MAE é o erro médio, e o melhor chute único para ele é a mediana. RMSE pune erros grandes, e o melhor chute é a média. Por isso a escolha da métrica pode mudar quem vence — guardem isso para os resultados.

## Rafael (4:00)

**7 — Correlatos (0:45).** Silva et al. comparam com o grupo pela regra IQR; Araújo et al. detectam anomalias sem rótulos; o ICPSet padroniza 30 milhões de itens; o Quanto Custa é um banco de preços. Nosso diferencial: preço condicional à compra, unidade normalizada, explicação e atuação no planejamento.

**8 — Dados (0:25).** 104.387 itens do Compras.gov.br, 12 meses, 261 famílias de material de escritório, divididos por data em treino, validação e teste.

**9 — Metodologia (0:35).** Percorrer o fluxo: limpar o texto, extrair atributos, normalizar a unidade, vetorizar, treinar os modelos e gerar alertas com SHAP. O alerta dispara quando o preço pago passa muito do estimado.

**10 — Unidade (0:35).** 29,5% dos itens trazem a quantidade da embalagem no campo da unidade, como "Caixa 12,00 UN". Sem converter, comparamos uma caixa com uma unidade: o preço típico cai de R$ 10 para R$ 0,24.

**11 — Distribuição (0:30).** Metade dos itens custa até R$ 2,28, mas a média é quatro mil vezes maior por causa de poucos valores enormes. Por isso o modelo usa o logaritmo do preço.

**12 — Variação na família (0:35).** Mesmo padronizado, o item mais caro da família custa 7,3 vezes o típico. Parte disso é legítima, e é isso que o modelo considera.

**13 — Teto (0:35).** Quase nenhuma compra passa do valor estimado, e a disputa dá 33,5% de desconto típico. Se há sobrepreço, ele está no planejamento. Em 38,8% dos preços absurdos, estimado e pago são iguais, então não dá para chamar de erro de digitação sem olhar o edital.

## Flavio (4:00)

**14 — Modelos (0:40).** Laranja são os métodos de referência, azul os modelos. O melhor modelo reduz o erro em 40,9% frente à prática atual (mediana por CATMAT).

**15 — A métrica muda o vencedor (0:40).** No MAE, a mediana por família vence; no RMSE, o XGBoost vence. É o que vimos nos fundamentos. Treinando o XGBoost com perda L1, a diferença cai de 10,9% para 2,3%. E o TF-IDF foi melhor que o BERT.

**16 — Alertas (0:30).** 630 alertas no teste, em três níveis. Os mais graves concentram os preços absurdos, que precisam ser conferidos no edital.

**17 — SHAP (0:25).** Exemplo do papel A4: pago R$ 370, esperado R$ 1,76. A explicação é correta, mas cita pedaços de texto que um auditor não entende.

**18 — Objetivos (0:35).** Ler a tabela: quatro objetivos atingidos e dois atingidos em parte — o erro (melhor só no RMSE) e as explicações.

**19 — O que aprendemos (0:35).** Agrupar bem importa mais que o modelo; a métrica precisa ser informada; explicação correta não é o mesmo que útil; e os dados abertos não bastam. Citar as limitações.

**20 — Conclusão (0:35).** 40,9% menos erro que a prática atual, objetivo atingido em parte, e os trabalhos futuros. Agradecer e abrir para perguntas.

---

## Perguntas prováveis (3 min)

- **Por que o modelo não venceu a mediana por família?** A mediana é o valor que minimiza o erro absoluto, então ela tem vantagem natural no MAE. No RMSE, que pune erros grandes, o modelo venceu.
- **Por que o BERT perdeu?** As descrições seguem um modelo padrão do CATMAT, e as diferenças são de pontuação e grafia, que os pedaços de letras do TF-IDF tratam melhor. Além disso, usamos o BERTimbau sem ajuste para comparar frases.
- **Os preços absurdos não estragam o modelo?** Testamos a winsorização, que limita os valores extremos do treino; o efeito foi pequeno. O passo certo é verificar esses casos no edital.
- **Como saber se um alerta é sobrepreço de verdade?** Não existe lista oficial de casos confirmados; por isso os alertas são indícios para um auditor investigar, e não conclusões.
