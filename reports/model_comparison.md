# Relatório de Comparação de Modelos

**Projeto**: Detecção de Sobrepreço em Compras Públicas  
**Data**: 2026-09-06  
**Escopo**: Material de escritório (CATMAT classes 75xx)  
**Período**: 05/2025 - 04/2026 (12 meses)

---

## Resumo Executivo

Este relatório apresenta a comparação sistemática de 5 modelos para estimativa de preços de referência e detecção de sobrepreço em compras públicas brasileiras:

- **Baseline**: CATMAT Median (prática atual)
- **RF_TFIDF**: Random Forest com TF-IDF character n-grams
- **RF_BERT**: Random Forest com BERTimbau embeddings
- **XGB_TFIDF**: XGBoost com TF-IDF
- **XGB_BERT**: XGBoost com BERTimbau

**Resultado Principal**: [A COMPLETAR após execução]

---

## 1. Metodologia

### 1.1 Design Experimental

**Design Fatorial 2×2**:
- **Fator 1 (Representação)**: TF-IDF vs BERTimbau
- **Fator 2 (Algoritmo)**: Random Forest vs XGBoost
- **Baseline**: CATMAT Median (referência)

### 1.2 Dataset

- **Total**: 104.387 itens de licitação
- **Após filtros**: ~85.000 itens com resultado homologado
- **Particionamento temporal**:
  - Treino: 05/2025 - 01/2026 (9 meses)
  - Validação: 02/2026 - 03/2026 (2 meses)
  - Teste: 04/2026 (1 mês)

### 1.3 Métricas de Avaliação

- **MAE (log)**: Mean Absolute Error em escala logarítmica
- **RMSE (log)**: Root Mean Squared Error em escala logarítmica
- **Price Ratio (R_i)**: observado / predito
- **Percentis**: P90, P95, P99 (para calibração de alertas)

---

## 2. Resultados

### 2.1 Performance Geral (Validation Set)

| Modelo | Algorithm | Representation | MAE (log) | RMSE (log) | R_i median |
|--------|-----------|----------------|-----------|------------|------------|
| [A COMPLETAR] | | | | | |

**Ordenado por MAE (menor = melhor)**

### 2.2 Comparação com Baseline

**CATMAT Median Baseline**:
- MAE (log): [valor]
- RMSE (log): [valor]
- Coverage: [%] (itens com código CATMAT válido)

**Melhoria do Melhor Modelo**:
- Redução de MAE: [%]
- Redução de RMSE: [%]

### 2.3 Análise Fatorial

**Efeito da Representação** (média de MAE):
- TF-IDF: [valor]
- BERTimbau: [valor]
- **Diferença**: [valor] ([%])

**Efeito do Algoritmo** (média de MAE):
- Random Forest: [valor]
- XGBoost: [valor]
- **Diferença**: [valor] ([%])

---

## 3. Análise de Alertas

### 3.1 Calibração de Thresholds

| Modelo | P90 | P95 | P99 |
|--------|-----|-----|-----|
| [A COMPLETAR] | | | |

### 3.2 Alertas Gerados (Test Set)

| Modelo | Total | Moderate | High | Critical |
|--------|-------|----------|------|----------|
| [A COMPLETAR] | | | | |

---

## 4. Interpretabilidade (SHAP)

### 4.1 Features Mais Importantes

**Top 5 features globais** (agregado de todos os alertas):
1. [feature] - [importância]
2. [feature] - [importância]
3. [feature] - [importância]
4. [feature] - [importância]
5. [feature] - [importância]

### 4.2 Exemplo de Explicação

**Alerta #1** (maior R_i):
- Item: [descrição]
- CATMAT: [código]
- Preço observado: R$ [valor]
- Preço predito: R$ [valor]
- Razão (R_i): [valor]x

**Fatores contribuintes**:
- Positivos (aumentaram previsão): [lista]
- Negativos (diminuíram previsão): [lista]

---

## 5. Discussão

### 5.1 Insights Principais

1. **[Insight 1]**: ...
2. **[Insight 2]**: ...
3. **[Insight 3]**: ...

### 5.2 Comparação TF-IDF vs BERTimbau

**TF-IDF (character n-grams)**:
- ✅ Vantagens: rápido, esparso, captura variações léxicas
- ❌ Desvantagens: não captura semântica

**BERTimbau (embeddings)**:
- ✅ Vantagens: semântica, sinônimos, contexto
- ❌ Desvantagens: computacionalmente custoso, denso

**Conclusão**: [qual é melhor e por quê]

### 5.3 Comparação Random Forest vs XGBoost

**Random Forest**:
- ✅ Vantagens: paralelizável, robusto a overfitting
- ❌ Desvantagens: pode ser lento em inferência

**XGBoost**:
- ✅ Vantagens: regularização, early stopping, rápido
- ❌ Desvantagens: hiperparâmetros mais sensíveis

**Conclusão**: [qual é melhor e por quê]

---

## 6. Recomendações

### 6.1 Modelo para Produção

**Modelo Recomendado**: [modelo]

**Justificativa**:
- Performance: [comparação com outros]
- Eficiência: [tempo de treinamento/inferência]
- Interpretabilidade: [facilidade de explicação]
- Manutenibilidade: [complexidade de atualização]

### 6.2 Threshold Recomendado

Para alertas críticos: **R_i > [valor]** (P99)

Isso corresponde a [%] dos itens sendo alertados, com expectativa de [%] de precisão baseado na validação.

### 6.3 Próximos Passos

**Curto prazo** (1-3 meses):
1. Implementar modelo em produção com pipeline automatizado
2. Validar alertas com amostra de casos reais
3. Ajustar thresholds com feedback de auditores

**Médio prazo** (3-6 meses):
1. Expandir para outras categorias CATMAT (serviços, TI, construção)
2. Incorporar features adicionais (modalidade licitação, região)
3. Validar com casos confirmados de irregularidade (TCU/CGU)

**Longo prazo** (6-12 meses):
1. Modelo de padrões temporais (sazonalidade, tendências)
2. Integração com sistemas de controle interno
3. API pública para consulta de preços de referência

---

## 7. Limitações

### 7.1 Dados

1. **num_participantes ausente**: Proxy de competitividade não disponível na API
2. **Escopo limitado**: Apenas material de escritório (CATMAT 75xx)
3. **Temporal coverage**: 12 meses podem não capturar ciclos completos
4. **Missing CATMAT**: ~15-20% dos itens sem código CATMAT válido

### 7.2 Modelagem

1. **Temporal split**: Não permite avaliar robustez a mudanças de longo prazo
2. **Categorical encoding**: Unseen categories (novos órgãos, CATMAT) marcadas como -1
3. **Text truncation**: BERT limitado a 512 tokens (pode perder contexto)

### 7.3 Validação

1. **Ground truth**: Não há labels de irregularidade confirmada
2. **Threshold calibration**: Baseado em percentis estatísticos, não em casos reais
3. **Generalização**: Performance em outras categorias CATMAT é desconhecida

---

## 8. Conclusão

[Síntese dos principais achados e recomendação final]

---

## Anexos

### A. Hyperparâmetros Utilizados

**Random Forest**:
```
n_estimators=200
max_depth=20
min_samples_split=10
n_jobs=-1
```

**XGBoost**:
```
n_estimators=300
max_depth=6
learning_rate=0.05
subsample=0.8
colsample_bytree=0.8
early_stopping_rounds=50
```

**TF-IDF**:
```
analyzer='char'
ngram_range=(3, 5)
max_features=10000
min_df=2
```

**BERTimbau**:
```
model='neuralmind/bert-base-portuguese-cased'
embedding_dim=768
max_seq_length=512
```

### B. Referências

1. Paper original: "Estimação de Preços de Referência e Detecção de Sobrepreço em Compras Públicas" (USP, 2024)
2. Lei 14.133/2021: Nova Lei de Licitações e Contratos
3. SHAP documentation: https://shap.readthedocs.io/
4. BERTimbau: https://huggingface.co/neuralmind/bert-base-portuguese-cased

---

**Gerado por**: Pipeline automatizado de detecção de sobrepreço  
**Última atualização**: 2026-09-06
