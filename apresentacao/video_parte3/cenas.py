"""Cenas da Parte 3 (Flavio): o que aparece na tela, o cartao e a fala.

`inicio` e o segundo do video em que a cena entra. Os valores aqui sao a
estimativa do roteiro; depois da gravacao eles sao ajustados pela transcricao.
"""

PARTE = 3
NOME = 'Flavio'

CENAS = [
    dict(id='00_titulo', inicio=0.0, tipo='titulo',
         linhas=['Modelos, atributos', 'explicáveis e alertas'],
         titulo='Modelos, atributos e alertas',
         subtitulo='Da base pronta até o alerta explicado',
         fala='Oi, eu sou o Flavio. Com a base pronta, agora vem o modelo.'),

    dict(id='01_atributos_antigos', inicio=4.0, tipo='codigo',
         arquivo='src/models/tabular.py', ini=45, fim=58, destaque=[(47, 48)],
         titulo='O modelo antigo',
         subtitulo='Além do texto, só 5 atributos: quantidade, classe, família, órgão e mês',
         fala='Na primeira versão, além do texto, o XGBoost recebia só cinco '
              'atributos: quantidade, classe, família, órgão e mês.'),

    dict(id='02_template_catmat', inicio=13.0, tipo='codigo',
         arquivo='src/preprocessing/catmat_template.py', ini=115, fim=135,
         destaque=[(115, 116)],
         titulo='Lendo a descrição do catálogo',
         subtitulo='"MATERIAL: PAPEL, COR: BRANCA" vira colunas com nome',
         fala='Só que o catálogo CATMAT descreve cada item no formato chave e '
              'valor: material, cor, largura. Esta função lê esses pares, e '
              'cada um vira uma coluna com nome.'),

    dict(id='03_atributos_novos', inicio=24.0, tipo='codigo',
         arquivo='src/models/tabular_plus.py', ini=183, fim=200,
         destaque=[(184, 185), (188, 193)],
         titulo='Atributos explicáveis',
         subtitulo='Preço típico do item, itens por embalagem, unidade e especificação',
         fala='No TabularEncoderPlus entram os atributos novos: o preço típico '
              'daquele item do catálogo, quantos itens vêm na embalagem, a '
              'unidade, a especificação técnica e o contexto da compra, como '
              'a UF.'),

    dict(id='04_sem_vazamento', inicio=37.0, tipo='codigo',
         arquivo='src/models/tabular_plus.py', ini=163, fim=182,
         destaque=[(170, 171)],
         titulo='Sem vazamento',
         subtitulo='Preço típico calculado fora da dobra, agrupado por licitação',
         fala='O cuidado aqui é não vazar a resposta. O preço típico é '
              'calculado só no treino, fora da dobra e agrupado por licitação. '
              'Assim nenhum item usa o próprio preço.'),

    dict(id='05_objetivo_l1', inicio=48.0, tipo='codigo',
         arquivo='scripts/run_experiment.py', ini=414, fim=426,
         destaque=[(420, 421)],
         titulo='Treino com erro absoluto',
         subtitulo='Modelos "_mae" usam L1, a mesma métrica da comparação',
         fala='Os modelos que terminam em "mae" treinam com erro absoluto, a '
              'mesma métrica que usamos para comparar com a mediana.'),

    dict(id='06_resultado', inicio=56.0, tipo='figura',
         arquivo='reports/figuras/fig_modelos_atributos.png',
         titulo='Erro 29% menor',
         subtitulo='MAE 0,41 na validação; vence a mediana por família em MAE e RMSE',
         fala='Com os atributos, o erro na validação caiu 29% em relação ao '
              'modelo anterior, e o modelo passou a vencer a mediana por '
              'família nas duas métricas.'),

    dict(id='07_razao', inicio=67.0, tipo='codigo',
         arquivo='src/models/generate_alerts.py', ini=62, fim=74,
         destaque=[(66, 66), (70, 72)],
         titulo='Quando vira alerta',
         subtitulo='Razão entre preço pago e estimado; limites nos percentis 90, 95 e 99',
         fala='Para gerar alertas, dividimos o preço pago pelo preço estimado. '
              'Os limites são os percentis 90, 95 e 99 dessa razão na '
              'validação.'),

    dict(id='08_severidade', inicio=76.0, tipo='codigo',
         arquivo='src/models/generate_alerts.py', ini=98, fim=112,
         destaque=[(105, 110)],
         titulo='Três níveis',
         subtitulo='No teste: 687 alertas, 77 críticos (pago 16,5× acima do estimado)',
         fala='Isso dá três níveis: moderado, alto e crítico. No teste foram '
              '687 alertas, 77 deles críticos.'),

    dict(id='09_shap_codigo', inicio=83.0, tipo='codigo',
         arquivo='src/models/explain_shap.py', ini=128, fim=144,
         destaque=[(133, 137)],
         titulo='Cada alerta explicado',
         subtitulo='SHAP com os pedaços de texto somados numa barra só',
         fala='Cada alerta vem com uma explicação SHAP. Aqui somamos todos os '
              'pedaços de texto numa barra só, para o auditor ler atributos '
              'com nome.'),

    dict(id='10_shap_antes_depois', inicio=92.0, tipo='figura',
         arquivo='apresentacao/video_parte3/fig_parcela_shap.png',
         legenda='Parcela da explicação SHAP (2.000 itens do teste)',
         titulo='Menos texto, mais motivo',
         subtitulo='Pesam mais o preço típico do item e os itens por embalagem',
         fala='Antes, 77% da explicação vinha do texto. Agora são 19%, e o '
              'que mais pesa é o preço típico do item e os itens por '
              'embalagem.'),

    dict(id='11_testes', inicio=103.0, tipo='terminal',
         linhas=[('$ .venv/bin/python -m pytest tests/ -q', (240, 240, 240)),
                 ('.' * 72 + ' [ 97%]', (110, 210, 140)),
                 ('..' + ' ' * 71 + '[100%]', (110, 210, 140)),
                 ('74 passed in 16.41s', (110, 210, 140))],
         titulo='Testes passando',
         subtitulo='Pré-processamento e leitura do template CATMAT',
         fala='Por fim, os testes: os 74 passam, cobrindo o pré-processamento '
              'e a leitura do template. Obrigado!'),
]

FIM = 110.0  # duracao estimada da parte, em segundos
