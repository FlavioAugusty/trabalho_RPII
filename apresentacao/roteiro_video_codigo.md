# Roteiro do vídeo do código (5 a 6 min, sem slides)

Duração-alvo: **5:45**. A divisão segue a ordem do pipeline, assim cada um explica
uma etapa completa e o vídeo conta uma história do dado bruto ao alerta:

| Parte | Quem | Tema | Tempo |
|---|---|---|---|
| Abertura | Todos | Apresentação do grupo | 0:15 |
| 1 | Gustavo | Visão geral, coleta e limpeza do texto | 1:45 |
| 2 | Rafael | Inflação, features e análise exploratória | 1:40 |
| 3 | Flavio | Modelos, atributos explicáveis, alertas e explicação | 1:50 |
| Fechamento | Flavio | Testes rodando + encerramento | 0:15 |

Os números de linha indicam onde parar a tela (no VS Code: `Ctrl+G` e digitar a linha).

---

## Abertura — todos (0:15)

Cada um aparece na câmera e diz o nome. Um diz: "Neste vídeo vamos mostrar o
código do nosso projeto de estimativa de preços de referência para detectar
sobrepreço em compras públicas."

## Parte 1 — Gustavo: visão geral, coleta e limpeza (1:45)

1. **`README.md`, tabela "O pipeline"** (0:20). "O projeto tem 12 etapas, e cada
   uma está em um arquivo. O `src/` tem a lógica, e o `scripts/` tem um script por
   etapa."
2. **`run_all.sh`, linha 23** (0:15). Rolar pelas 6 etapas. "Este arquivo roda
   tudo em ordem: coleta, pré-processamento, análise, modelagem, explicação e
   figuras."
3. **`config.py`, linha 29** (0:10). "Aqui definimos o escopo: as quatro classes
   CATMAT de material de escritório."
4. **`src/preprocessing/sanitization.py`, linha 81** (0:20). Mostrar `sanitize()`.
   "Cada descrição passa por estes passos: normalizar caracteres, minúsculas,
   tokenizar, corrigir ortografia e lematizar." Ir à **linha 178**:
   "a correção usa a distância de Levenshtein contra o vocabulário do próprio
   corpus."
5. **`src/preprocessing/entities.py`, linhas 173 e 243** (0:15). "Aqui extraímos
   o produto principal e as características técnicas, como cor, material e
   gramatura."
6. **`src/preprocessing/units.py`, linha 130** (0:25). Mostrar `parse_api_unit()`.
   "Este é um dos achados mais importantes: 29,5% dos itens trazem a quantidade da
   embalagem no campo da unidade, como 'Caixa 12,00 UN'. Esta função lê esse
   número e divide o preço, para comparar unidade com unidade."

## Parte 2 — Rafael: inflação, features e análise (1:40)

1. **`src/preprocessing/deflation.py`, linha 116** (0:20). "Para comparar preços
   de meses diferentes, acumulamos a variação mensal do IPCA." Ir à **linha 133**:
   "e corrigimos cada preço para abril de 2026."
2. **`src/features/build_features.py`, linha 110** (0:20). "A divisão dos dados é
   por data: treino até janeiro, validação em fevereiro e março, teste em abril.
   Assim o modelo é testado em compras que ainda não viu." Ir à **linha 157**:
   "o alvo é o logaritmo do preço, porque os preços são muito desiguais."
3. **`src/features/vectorize_tfidf.py`, linha 44** (0:15). "O texto vira números
   com TF-IDF sobre pedaços de 3 a 5 letras, o que torna o modelo resistente a
   diferenças de pontuação."
4. **`scripts/run_eda.py`, linhas 244 e 263** (0:20). "Na análise exploratória,
   descobrimos que o preço estimado funciona como teto e que o preço varia 7,3
   vezes dentro da mesma família."
5. **`scripts/build_anomaly_triage.py`, linha 66** (0:25). Mostrar `diagnose()`.
   "Para os preços absurdos, não apagamos nada: este código verifica se o estimado
   é igual ao pago e se a conta fecha." Abrir **`reports/triagem_anomalias.csv`**:
   "cada caso sai com o link do edital no PNCP, para alguém conferir."

## Parte 3 — Flavio: modelos, atributos explicáveis, alertas e explicação (1:50)

> Versão editada (câmera + cenas de código), com fala completa e tempos:
> `apresentacao/video_parte3/README.md`.

1. **`src/models/tabular.py`, linha 51** (0:10). "Na primeira versão, além do
   texto, o modelo recebia só quantidade, classe, família, órgão e mês."
2. **`src/preprocessing/catmat_template.py`, linha 115** (0:15). Mostrar
   `parse_template()`. "O catálogo CATMAT descreve cada item como 'CHAVE: VALOR'.
   Esta função lê esses pares, como material, cor e largura, e cada um vira uma
   coluna com nome."
3. **`src/models/tabular_plus.py`, linha 89** (0:25). "Aqui estão os atributos
   explicáveis: itens por embalagem, preço típico do item de catálogo,
   especificação técnica, UF e se a compra era exclusiva para ME/EPP." Ir à
   **linha 171**: "o preço típico é calculado fora da dobra, agrupado por
   licitação, então nenhum item usa o próprio preço."
4. **`src/models/train_xgboost.py`, linha 46** (0:10). "O parâmetro `objective`
   escolhe se o modelo minimiza o erro absoluto ou o quadrático."
5. **`scripts/run_experiment.py`, linha 75** (0:10). "O experimento compara os
   modelos com e sem esses atributos, na mesma base."
6. **`src/models/generate_alerts.py`, linhas 43 e 88** (0:10). "Os limites dos
   alertas vêm dos percentis 90, 95 e 99 da validação."
7. **`src/models/explain_shap.py`, linha 133** (0:15). "Cada alerta recebe uma
   explicação SHAP. Aqui somamos todos os pedaços de texto numa única barra, e
   assim o auditor vê só atributos com nome." Abrir
   **`reports/figuras/fig_shap_atributos_tfidf.png`**.
8. **`reports/atributos_resultados.md`** (0:15). "Com os atributos, o erro caiu
   29%, e o modelo passou a vencer a mediana por família nas duas métricas. A
   parte da explicação que vinha do texto caiu de 77% para 19%."

## Fechamento — Flavio (0:15)

No terminal, rodar `.venv/bin/python -m pytest tests/ -q` (no Windows,
`.venv\Scripts\python -m pytest tests/ -q`; leva cerca de 40 s) e mostrar
"74 passed". "Os testes cobrem o pré-processamento e a leitura do template
CATMAT. Obrigado!"

---

## Dicas de gravação

- **Abram o código no VS Code**, não no GitHub: a fonte fica maior e dá para pular
  direto para a linha. Aumentem a fonte (`Ctrl` + `+`) antes de gravar.
- **Não rodem o pipeline inteiro no vídeo**: leva cerca de 1 hora. Os testes são a
  demonstração ao vivo.
- **Todos precisam aparecer**: gravem no Meet ou Zoom com câmera ligada e tela
  compartilhada, passando a tela para quem estiver falando.
- **Cronometrem um ensaio**: o roteiro dá 5:45. Se passar de 6 minutos, cortem os
  itens com 0:10 ou 0:15.
