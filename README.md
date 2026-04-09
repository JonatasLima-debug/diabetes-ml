# Previsão de Diabetes com Machine Learning

Projeto de portfólio de Data Science e Machine Learning para previsão de diabetes utilizando o dataset Pima Indians Diabetes. O pipeline completo cobre desde o pré-processamento dos dados até a visualização dos resultados em um dashboard interativo no Power BI integrado com o modelo treinado via script Python.

---

## Resultados

| Modelo | ROC-AUC (cross-validation) |
|---|---|
| Random Forest | **0.903** |
| Rede Neural (MLP) | 0.873 |
| SVM | 0.861 |
| Regressão Logística | 0.841 |
| Naive Bayes | 0.822 |
| Árvore de Decisão | 0.740 |

**Métricas do modelo final (Random Forest) no conjunto de teste:**

| Métrica | Valor |
|---|---|
| Acurácia | 75% |
| Recall (diabéticos) | 72% |
| ROC-AUC | 0.903 |
| F1-Score (diabéticos) | 0.67 |

---

## Estrutura do projeto

```
Diabetes/
├── data/
│   ├── diabetes.csv               # base original
│   ├── diabetes_limpo.csv         # base após pré-processamento
│   └── comparativo_teste.csv      # predições vs valores reais no conjunto de teste
├── models/
│   ├── modelo_diabetes_rf.pkl     # modelo Random Forest treinado
│   └── scaler_diabetes.pkl        # StandardScaler ajustado no treino
├── notebooks/
│   ├── Preprocessamento dos dados.ipynb     # EDA, limpeza, outliers e SMOTE
│   └── Divisão das bases-Treinamento.ipynb  # split, treinamento e avaliação
├── PowerBi/
│   └── dashboard.pbix             # dashboard integrado com o modelo via Python
├── predict.py                     # script de predição para novos dados
└── README.md
```

---

## Pipeline

```
Dados brutos → EDA → Tratamento de nulos → Detecção de outliers
→ Train/Test Split → StandardScaler → SMOTE
→ Comparação de 6 algoritmos → GridSearchCV → Avaliação → Power BI
```

### 1. Pré-processamento (`Preprocessamento dos dados.ipynb`)
- Análise exploratória com distribuições, correlações e boxplots por classe
- Identificação e substituição de zeros biologicamente impossíveis por `NaN` nas colunas `Glucose`, `BloodPressure`, `BMI`, `Insulin` e `SkinThickness`
- Imputação pela mediana com `SimpleImputer`
- Detecção de outliers com método IQR

### 2. Treinamento (`Divisão das bases-Treinamento.ipynb`)
- Divisão estratificada 80/20 com `train_test_split`
- Normalização com `StandardScaler` (fit apenas no treino)
- Balanceamento com SMOTE (apenas no treino): 400 vs 214 → 400 vs 400
- Comparação de 6 algoritmos com cross-validation de 10 folds (métrica: ROC-AUC)
- Ajuste fino do Random Forest com `GridSearchCV`
- Avaliação final: matriz de confusão, curva ROC e relatório de classificação

### 3. Dashboard Power BI (`PowerBi/dashboard.pbix`)
O dashboard executa o modelo diretamente via script Python nativo do Power BI, sem necessidade de exportar arquivos intermediários. Contém quatro páginas:

- **Visão geral** — total de pacientes, distribuição de risco e probabilidade média
- **Perfil de risco** — dispersão Glicose vs IMC por faixa de risco
- **Análise por idade** — risco médio por faixa etária
- **Análise do modelo** — comparativo entre predições e valores reais, matriz de erros e tabela de casos incorretamente classificados

---

## Como usar

### Pré-requisitos

```bash
pip install pandas scikit-learn imbalanced-learn joblib matplotlib seaborn
```

### Rodar o script de predição

```bash
python predict.py
```

O script carrega o modelo e o scaler salvos, aplica as predições na base `diabetes_limpo.csv` e retorna um dataframe com as colunas `Predicao`, `Probabilidade_Diabetes` e `Faixa_Risco`.

### Abrir o dashboard

1. Instale o [Power BI Desktop](https://powerbi.microsoft.com/pt-br/desktop/)
2. Certifique-se de que Python está configurado em `Arquivo → Opções → Script do Python`
3. Abra `PowerBi/dashboard.pbix`
4. Atualize o caminho `BASE_DIR` no script interno para o diretório local do projeto
5. Clique em **Atualizar**

---

## Sobre o dataset

O [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) contém dados clínicos de 768 mulheres acima de 21 anos de origem Pima. A variável alvo `Outcome` indica a presença (1) ou ausência (0) de diabetes.

| Feature | Descrição |
|---|---|
| Pregnancies | Número de gestações |
| Glucose | Concentração de glicose plasmática |
| BloodPressure | Pressão arterial diastólica (mm Hg) |
| SkinThickness | Espessura da dobra cutânea (mm) |
| Insulin | Insulina sérica (mu U/ml) |
| BMI | Índice de massa corporal |
| DiabetesPedigreeFunction | Histórico familiar de diabetes |
| Age | Idade em anos |

---

## Tecnologias

- Python 3.12
- pandas, numpy, matplotlib, seaborn
- scikit-learn, imbalanced-learn
- joblib
- Power BI Desktop

---

## Autor

Projeto desenvolvido como portfólio de Machine Learning e Data Science.
