# Roteiro do vídeo do código (5 a 6 min, sem slides)

Duração-alvo: **5:35**. A divisão segue a ordem do pipeline, assim cada um explica
uma etapa completa e o vídeo conta uma história do dado bruto ao alerta:

| Parte | Quem | Tema | Tempo |
|---|---|---|---|
| Abertura | Todos | Apresentação do grupo | 0:15 |
| 1 | Gustavo | Visão geral, coleta e limpeza do texto | 1:45 |
| 2 | Rafael | Inflação, features e análise exploratória | 1:40 |
| 3 | Flavio | Modelos, alertas e explicação | 1:40 |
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
2. **`src/features/build_features.py`, linha 62** (0:20). "A divisão dos dados é
   por data: treino até janeiro, validação em fevereiro e março, teste em abril.
   Assim o modelo é testado em compras que ainda não viu." Ir à **linha 109**:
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

## Parte 3 — Flavio: modelos, alertas e explicação (1:40)

1. **`src/models/tabular.py`, linha 51** (0:15). "Além do texto, o modelo recebe
   quantidade, classe, família, órgão e mês. A mesma classe é usada pelo Random
   Forest e pelo XGBoost, para a comparação ser justa."
2. **`src/models/baseline_iqr.py`, linha 56** (0:15). "Esta é a referência mais
   forte: a mediana da família, com a regra do IQR."
3. **`src/models/train_xgboost.py`, linha 46** (0:20). "No XGBoost, o parâmetro
   `objective` escolhe se o modelo minimiza o erro absoluto ou o quadrático. Isso
   explica por que o vencedor muda conforme a métrica."
4. **`scripts/run_experiment.py`, linha 73** (0:15). "O experimento treina os nove
   modelos e guarda as previsões, então pode ser interrompido e retomado."
5. **`src/models/generate_alerts.py`, linhas 43 e 88** (0:15). "Os limites dos
   alertas vêm dos percentis 90, 95 e 99 da validação, e definem os níveis
   moderado, alto e crítico."
6. **`src/models/explain_shap.py`, linha 102** (0:10). "Cada alerta recebe uma
   explicação SHAP, mostrando o que aumentou ou diminuiu o preço esperado."
7. **`reports/experiment_final.json`, linha 28** (0:10). "Aqui estão os
   resultados. O melhor modelo, XGBoost com TF-IDF e perda L1, reduz o erro em
   40,9% frente à prática atual."

## Fechamento — Flavio (0:15)

No terminal, rodar `.venv/bin/python -m pytest tests/ -q` (leva cerca de 15 s) e
mostrar "68 passed". "Os testes cobrem as etapas de pré-processamento. Obrigado!"

---

## Dicas de gravação

- **Abram o código no VS Code**, não no GitHub: a fonte fica maior e dá para pular
  direto para a linha. Aumentem a fonte (`Ctrl` + `+`) antes de gravar.
- **Não rodem o pipeline inteiro no vídeo**: leva cerca de 1 hora. Os testes são a
  demonstração ao vivo.
- **Todos precisam aparecer**: gravem no Meet ou Zoom com câmera ligada e tela
  compartilhada, passando a tela para quem estiver falando.
- **Cronometrem um ensaio**: o roteiro dá 5:35. Se passar de 6 minutos, cortem os
  itens com 0:10 ou 0:15.
