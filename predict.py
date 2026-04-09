import joblib
import pandas as pd
import os

# caminho relativo — funciona em qualquer máquina
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

modelo = joblib.load(os.path.join(BASE_DIR, 'models', 'modelo_diabetes_rf.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'models', 'scaler_diabetes.pkl'))

df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'diabetes_limpo.csv'))

X = df.drop('Outcome', axis=1)
X_scaled = scaler.transform(X)

df['Predicao']               = modelo.predict(X_scaled)
df['Probabilidade_Diabetes'] = modelo.predict_proba(X_scaled)[:, 1].round(3)
df['Faixa_Risco']            = pd.cut(
    df['Probabilidade_Diabetes'],
    bins  = [0, 0.3, 0.6, 1.0],
    labels= ['Baixo', 'Medio', 'Alto']
)

dataset = df