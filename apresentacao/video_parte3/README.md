# Vídeo de código, Parte 3 (Flavio): roteiro e edição

Duração alvo: **1:50** (273 palavras, ritmo de fala normal). Limite: 2:00.

A edição segue o estilo da Parte 2 (Rafael): código ou figura à esquerda, câmera
no canto superior direito e um cartão com título abaixo. As cenas prontas estão
em `cenas/`. Você só grava a câmera falando; o código entra na edição.

## Roteiro

| Tempo | Tela (cena) | Fala |
|---|---|---|
| 0:00 | `00_titulo`: título da Parte 3 | Oi, eu sou o Flavio. Com a base pronta, agora vem o modelo. |
| 0:04 | `01`: `src/models/tabular.py`, linhas 47–48 | Na primeira versão, além do texto, o XGBoost recebia só cinco atributos: quantidade, classe, família, órgão e mês. |
| 0:13 | `02`: `src/preprocessing/catmat_template.py`, linha 115 | Só que o catálogo CATMAT descreve cada item no formato chave e valor: material, cor, largura. Esta função lê esses pares, e cada um vira uma coluna com nome. |
| 0:24 | `03`: `src/models/tabular_plus.py`, linhas 184–193 | No TabularEncoderPlus entram os atributos novos: o preço típico daquele item do catálogo, quantos itens vêm na embalagem, a unidade, a especificação técnica e o contexto da compra, como a UF. |
| 0:37 | `04`: `tabular_plus.py`, linhas 170–171 | O cuidado aqui é não vazar a resposta. O preço típico é calculado só no treino, fora da dobra e agrupado por licitação. Assim nenhum item usa o próprio preço. |
| 0:48 | `05`: `scripts/run_experiment.py`, linhas 420–421 | Os modelos que terminam em "mae" treinam com erro absoluto, a mesma métrica que usamos para comparar com a mediana. |
| 0:56 | `06`: `reports/figuras/fig_modelos_atributos.png` | Com os atributos, o erro na validação caiu 29% em relação ao modelo anterior, e o modelo passou a vencer a mediana por família nas duas métricas. |
| 1:07 | `07`: `src/models/generate_alerts.py`, linhas 66–72 | Para gerar alertas, dividimos o preço pago pelo preço estimado. Os limites são os percentis 90, 95 e 99 dessa razão na validação. |
| 1:16 | `08`: `generate_alerts.py`, linhas 105–110 | Isso dá três níveis: moderado, alto e crítico. No teste foram 687 alertas, 77 deles críticos. |
| 1:23 | `09`: `src/models/explain_shap.py`, linhas 133–137 | Cada alerta vem com uma explicação SHAP. Aqui somamos todos os pedaços de texto numa barra só, para o auditor ler atributos com nome. |
| 1:32 | `10`: gráfico antes × depois da parcela SHAP | Antes, 77% da explicação vinha do texto. Agora são 19%, e o que mais pesa é o preço típico do item e os itens por embalagem. |
| 1:43 | `11`: terminal com `74 passed` | Por fim, os testes: os 74 passam, cobrindo o pré-processamento e a leitura do template. Obrigado! |

De onde vêm os números: `reports/atributos_resultados.md` (MAE 0,4068 contra
0,5765, queda de 29%; texto de 76,9% para 19,3%) e
`reports/xgb_tfidf_attr_mae_atributos_alerts.csv` (687 alertas: 334 moderados,
276 altos e 77 críticos; limites 2,09 / 3,95 / 16,55). Os 74 testes passaram em
16 s nesta máquina.

## Como gravar

- Grave só a câmera, na horizontal, em 720p ou mais, com o rosto centralizado.
  O quadro da câmera no vídeo final é 16:9 e corta um pouco das bordas.
- Leia a fala de cada linha e faça uma pausa curta (1 s) entre as linhas. Na
  edição eu ajusto a troca das cenas pela transcrição, então não precisa bater
  os tempos da tabela.
- Se errar, pare, respire e repita a frase inteira. Eu corto o trecho errado.
- Suba o arquivo no Drive com o link "qualquer pessoa com o link" e me mande.

## Como a edição é montada

```bash
# 1. gerar as cenas (já estão em cenas/; só precisa rodar se mudar algo)
python apresentacao/video_parte3/fig_parcela_shap.py
python apresentacao/video_parte3/gerar_cenas.py

# 2. montar o vídeo com a gravação (tempos.json é opcional)
cd apresentacao/video_parte3
python montar_video.py gravacao.mp4 parte3_flavio.mp4 --tempos tempos.json
```

Arquivos:

- `cenas.py`: lista das cenas, com arquivo, linhas destacadas, cartão, fala e
  tempo de entrada.
- `gerar_cenas.py`: desenha as cenas em 1920×1080 (Pillow + Pygments).
- `fig_parcela_shap.py`: gráfico antes × depois da parcela SHAP, a partir de
  `reports/importancia_shap_*_atributos.json`.
- `montar_video.py`: troca as cenas nos tempos e coloca a câmera no quadro
  azul (ffmpeg, H.264 + AAC).

## Edição feita (gravação de 23/11)

Resultado: `parte3_flavio.mp4` (1:57, 1920×1080, 6 MB). A gravação bruta tinha 2:32.

- `cortar_gravacao.py` tirou trechos que só repetiam a tela ("como você pode
  ver", "Passando para os atributos", "E passando aqui para o Run Experiment",
  "Agora, na função de Generate Alerts", "Depois disso, nesse gráfico aqui,
  pode ver que", "aqui eu vou mostrar os testes") e o final depois de
  "Agradeço aqui pelo tempo". Também encurtou as pausas e acelerou o vídeo para
  1,1×, sem mudar o tom da voz.
- `tempos.json` guarda o início de cada cena no vídeo cortado. Cada cena entra
  0,25 s antes da primeira palavra dela.

```bash
cd apresentacao/video_parte3
python cortar_gravacao.py bruto.mp4 transcricao.json cortado.mp4 tempos.json
python montar_video.py cortado.mp4 parte3_flavio.mp4 --tempos tempos.json
```
