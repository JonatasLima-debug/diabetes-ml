# Previsão de Diabetes com Machine Learning

Projeto de classificação para prever diabetes a partir de dados clínicos (dataset *Pima Indians Diabetes*), do pré-processamento à avaliação do modelo, com um dashboard em Power BI que consome o modelo treinado via Python.

> Projeto educacional. **Não é uma ferramenta de diagnóstico.**

<!-- Adicione aqui um print do dashboard: -->
<!-- ![Dashboard Power BI](reports/figures/dashboard.png) -->

## Resultados

Modelo final: **Random Forest**, avaliado em 154 pacientes de teste que não participaram de nenhuma etapa de treino ou ajuste.

| Métrica (teste) | Valor |
|---|---|
| ROC-AUC | **0,81** |
| Recall (diabéticos) | **0,81** |
| Precisão (diabéticos) | 0,59 |
| F1 (diabéticos) | 0,68 |
| Acurácia | 0,73 |

O modelo detecta cerca de 8 em cada 10 casos de diabetes, ao custo de alguns alarmes falsos, um compromisso aceitável em triagem. A variável mais importante é a **glicose**, seguida de **IMC** e **idade**.

| Modelo | ROC-AUC (validação cruzada, 10 dobras) |
|---|---|
| Regressão Logística | 0,843 |
| SVM | 0,835 |
| Naive Bayes | 0,831 |
| Random Forest (padrão) | 0,819 |
| Rede Neural (MLP) | 0,809 |
| Árvore de Decisão | 0,677 |
| Baseline (dummy) | 0,500 |

O Random Forest ajustado chega a 0,838 na validação cruzada. Os quatro melhores modelos estão estatisticamente próximos; o Random Forest foi mantido por alimentar o dashboard e permitir análise de importância das variáveis.

| Matriz de confusão e curva ROC | Importância das variáveis |
|---|---|
| ![ROC](reports/figures/04_confusao_roc.png) | ![Importância](reports/figures/04_importancia_variaveis.png) |

## Estrutura do projeto

```
diabetes-ml/
├── data/
│   ├── diabetes.csv              # base original
│   ├── diabetes_limpo.csv        # base completa limpa (usada pelo predict.py e pelo dashboard)
│   ├── comparativo_teste.csv     # predições vs. valores reais no conjunto de teste
│   └── processed/                # treino.csv e teste.csv (limpos, sem escala)
├── models/
│   ├── modelo_diabetes_rf.pkl    # Random Forest treinado
│   ├── scaler_diabetes.pkl       # StandardScaler ajustado no treino
│   └── imputer_mediana.pkl       # imputer (mediana do treino)
├── notebooks/
│   ├── 01_exploracao_dados.ipynb
│   ├── 02_preparacao_dados.ipynb
│   ├── 03_modelagem.ipynb
│   └── 04_avaliacao.ipynb
├── powerbi/
│   └── dashboard.pbix
├── reports/figures/              # gráficos exportados pelos notebooks
├── predict.py
├── requirements.txt
└── README.md
```

## Metodologia

Os notebooks são sequenciais; cada um lê a saída do anterior.

| Notebook | O que faz |
|---|---|
| `01_exploracao_dados` | Estrutura da base, balanceamento do alvo, zeros inválidos, distribuições, correlações e outliers |
| `02_preparacao_dados` | Zeros inválidos → `NaN`, split estratificado 80/20 e imputação pela mediana **ajustada só no treino** |
| `03_modelagem` | Comparação de 6 algoritmos + baseline e ajuste do Random Forest com `GridSearchCV`, sempre dentro de um *pipeline* (`StandardScaler → SMOTE → modelo`) |
| `04_avaliacao` | Métricas no teste, matriz de confusão, curva ROC, análise de limiar, importância das variáveis e exportação do comparativo para o dashboard |

### Cuidados contra vazamento de dados

- A imputação é ajustada **após** o split, só com o treino.
- Padronização e SMOTE rodam **dentro** de cada dobra da validação cruzada. Aplicar SMOTE antes da validação infla o ROC-AUC, pois amostras sintéticas derivadas de pacientes da dobra de validação acabam no treino.
- O conjunto de teste só é usado no notebook 04.

## Dashboard Power BI

O arquivo `powerbi/dashboard.pbix` executa o modelo via script Python nativo do Power BI e tem quatro páginas:

- **Visão geral:** total de pacientes, distribuição de risco e probabilidade média
- **Perfil de risco:** dispersão Glicose × IMC por faixa de risco
- **Análise por idade:** risco médio por faixa etária
- **Análise do modelo:** predições vs. valores reais, matriz de erros e casos classificados incorretamente

As faixas de risco (Baixo < 0,3 ≤ Médio < 0,6 ≤ Alto) são calculadas sobre toda a base, que inclui pacientes de treino. Para medir desempenho, use a página *Análise do modelo*, baseada apenas no conjunto de teste.

## Como reproduzir

```bash
git clone https://github.com/JonatasLima-debug/diabetes-ml.git
cd diabetes-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Execute os notebooks na ordem (`01` → `04`) ou, para só gerar as predições com o modelo salvo:

```bash
python predict.py
```

> Os arquivos `.pkl` dependem da versão do scikit-learn. Se houver erro ao carregá-los, rode os notebooks `02` → `04` no seu ambiente para regenerá-los.

### Abrir o dashboard

1. Instale o [Power BI Desktop](https://powerbi.microsoft.com/pt-br/desktop/)
2. Configure o Python em `Arquivo → Opções → Script do Python`
3. Abra `powerbi/dashboard.pbix`
4. Atualize `BASE_DIR` no script interno para o diretório local do projeto
5. Clique em **Atualizar**

## Sobre o dataset

O [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) reúne dados clínicos de 768 mulheres com mais de 21 anos, de origem Pima. A variável alvo `Outcome` indica diabetes (1) ou não (0). Cerca de 35% dos pacientes são positivos.

| Variável | Descrição |
|---|---|
| Pregnancies | Número de gestações |
| Glucose | Glicose plasmática |
| BloodPressure | Pressão arterial diastólica (mm Hg) |
| SkinThickness | Espessura da dobra cutânea (mm) |
| Insulin | Insulina sérica (mu U/ml) |
| BMI | Índice de massa corporal |
| DiabetesPedigreeFunction | Histórico familiar de diabetes |
| Age | Idade em anos |

Em `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` e `BMI`, o valor 0 representa dado ausente (49% em `Insulin`, 30% em `SkinThickness`) e é tratado como tal.

## Limitações e próximos passos

- Base pequena (154 pacientes no teste): as métricas têm margem de erro considerável.
- População restrita (mulheres Pima); não generaliza para outros grupos.
- Definir o limiar de decisão por validação cruzada para priorizar o recall.
- Testar *gradient boosting* (XGBoost, LightGBM) e calibração de probabilidades.

## Tecnologias

Python · pandas · NumPy · scikit-learn · imbalanced-learn · matplotlib · seaborn · Jupyter · Power BI
