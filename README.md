# Previsão de Diabetes com Machine Learning

Este projeto demonstra a aplicação de **Machine Learning supervisionado a dados clínicos** para estimar a probabilidade de um paciente apresentar diabetes a partir de características como glicose, IMC, idade, pressão arterial e histórico familiar.

A ideia fundamental do projeto é transformar **dados clínicos em uma previsão de risco**, utilizando algoritmos de classificação capazes de identificar padrões associados à presença ou ausência de diabetes. Para isso, o projeto percorre todo o fluxo de um problema real de Data Science: preparação e análise dos dados, tratamento de inconsistências, balanceamento das classes, treinamento de diferentes modelos, comparação de desempenho, seleção e otimização do modelo final e, por fim, disponibilização das previsões para análise.

O projeto utiliza o **Pima Indians Diabetes Dataset**, no qual cada registro representa uma paciente e contém características clínicas associadas a um resultado conhecido (`Outcome`), indicando a presença ou ausência de diabetes. A partir desses dados, o modelo aprende relações entre as características de entrada e o resultado observado, permitindo posteriormente gerar uma **classificação e uma probabilidade estimada de diabetes para novos registros**.

## O que o projeto busca

O objetivo principal não é apenas obter a maior acurácia possível, mas demonstrar um **processo completo de construção e avaliação de um modelo de classificação**.

Entre os principais objetivos estão:

- Investigar e preparar adequadamente os dados antes do treinamento;
- Identificar problemas de qualidade, como valores ausentes representados por zeros;
- Analisar a distribuição das variáveis e possíveis outliers;
- Lidar com o desbalanceamento entre pacientes diabéticas e não diabéticas;
- Comparar diferentes algoritmos de classificação utilizando uma métrica adequada ao problema;
- Otimizar o modelo com melhor desempenho;
- Avaliar não apenas quantas previsões estão corretas, mas também a capacidade do modelo de identificar pacientes com diabetes;
- Transformar as previsões do modelo em informações visuais e interpretáveis por meio de um dashboard.

## O que o projeto entrega

Ao final do pipeline, o projeto entrega três componentes principais:

### 1. Modelo de Machine Learning treinado

Após a comparação entre seis algoritmos, o **Random Forest** apresentou o maior ROC-AUC médio na validação cruzada e foi selecionado para a etapa de otimização e avaliação final.

O modelo treinado é armazenado para que possa ser reutilizado sem a necessidade de realizar todo o processo de treinamento novamente.

### 2. Sistema de predição para novos dados

O script `predict.py` utiliza o modelo e o `StandardScaler` previamente treinados para processar os dados e gerar, para cada registro:

- `Predicao` — classificação prevista pelo modelo;
- `Probabilidade_Diabetes` — probabilidade estimada de pertencimento à classe diabetes;
- `Faixa_Risco` — categorização da probabilidade para facilitar a interpretação.

Dessa forma, o resultado deixa de ser apenas uma saída técnica do algoritmo e passa a representar uma informação que pode ser analisada posteriormente.

### 3. Dashboard interativo no Power BI

As previsões geradas pelo modelo são integradas ao **Power BI**, permitindo explorar os resultados de diferentes perspectivas.

O dashboard apresenta informações gerais sobre os pacientes, distribuição das faixas de risco, relação entre características clínicas e risco estimado, comportamento do risco por idade e o desempenho do próprio modelo.

Assim, o projeto estabelece uma conexão entre **Machine Learning, análise de dados e Business Intelligence**, levando o resultado do modelo desde o treinamento em Python até uma interface visual para exploração dos resultados.

> **Importante:** este projeto possui finalidade acadêmica e de portfólio. As probabilidades e classificações produzidas pelo modelo representam resultados estatísticos obtidos a partir do dataset utilizado e **não constituem diagnóstico médico nem devem ser utilizadas isoladamente para decisões clínicas**.

---

## Resultados

A comparação dos modelos foi realizada utilizando **ROC-AUC em validação cruzada de 10 folds**, permitindo avaliar a capacidade dos algoritmos de distinguir pacientes com e sem diabetes em diferentes divisões dos dados de treinamento.

O Random Forest apresentou o maior ROC-AUC médio entre os seis algoritmos avaliados e, por isso, foi selecionado para a etapa de otimização com `GridSearchCV`.

### Comparação dos modelos

| Modelo | ROC-AUC (cross-validation) |
|---|---|
| Random Forest | **0.903** |
| Rede Neural (MLP) | 0.873 |
| SVM | 0.861 |
| Regressão Logística | 0.841 |
| Naive Bayes | 0.822 |
| Árvore de Decisão | 0.740 |

### Métricas do modelo final

Após a otimização, o Random Forest foi avaliado em um conjunto de teste separado, permitindo medir seu desempenho sobre dados que não participaram do treinamento.

| Métrica | Valor |
|---|---|
| Acurácia | 75% |
| Recall (diabéticos) | 72% |
| ROC-AUC | 0.903 |
| F1-Score (diabéticos) | 0.67 |

O **recall de 72% para a classe diabética** indica que o modelo identificou 72% dos casos positivos presentes no conjunto de teste. Essa métrica é particularmente relevante neste contexto porque permite observar quantos dos casos de diabetes conhecidos foram corretamente identificados pelo modelo.

A combinação dessas métricas fornece uma visão mais completa do comportamento do classificador do que a acurácia isoladamente, especialmente em um problema no qual os erros de classificação entre as duas classes possuem características diferentes.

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
