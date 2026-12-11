"""Aplica o modelo treinado à base limpa e gera probabilidade e faixa de risco.

Uso local:      python predict.py
Power BI:       este é o mesmo script usado no dashboard; lá, `BASE_DIR` precisa
                apontar para a pasta do projeto, pois `__file__` não existe no
                ambiente Python do Power BI. O Power BI lê a variável `dataset`.

Atenção: a base `diabetes_limpo.csv` contém todos os pacientes, inclusive os de
treino. As faixas de risco servem para visualização; para medir desempenho,
use apenas `data/comparativo_teste.csv` (pacientes de teste).
"""
import os

import joblib
import pandas as pd

# caminho relativo ao script, funciona em qualquer máquina
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

modelo = joblib.load(os.path.join(BASE_DIR, 'models', 'modelo_diabetes_rf.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'models', 'scaler_diabetes.pkl'))

df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'diabetes_limpo.csv'))

X = df.drop('Outcome', axis=1)
X_scaled = scaler.transform(X)

df['Predicao'] = modelo.predict(X_scaled)
df['Probabilidade_Diabetes'] = modelo.predict_proba(X_scaled)[:, 1].round(3)
df['Faixa_Risco'] = pd.cut(
    df['Probabilidade_Diabetes'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Baixo', 'Medio', 'Alto'],
    include_lowest=True,  # sem isso, probabilidade exatamente 0 viraria NaN
)

dataset = df

if __name__ == '__main__':
    print(df[['Outcome', 'Predicao', 'Probabilidade_Diabetes', 'Faixa_Risco']].head(10))
    print('\nPacientes por faixa de risco:')
    print(df['Faixa_Risco'].value_counts().reindex(['Baixo', 'Medio', 'Alto']).to_string())
