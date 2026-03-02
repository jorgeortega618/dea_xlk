import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Code cell 0
code_setup = """# Requirement Installation (Uncomment if needed)
# !pip install pandas numpy yfinance scipy matplotlib seaborn
import warnings
warnings.filterwarnings('ignore')
"""

# Markdown 1
md_intro = """# Análisis Envolvente de Datos (DEA) en el Sector Tecnológico (XLK)
**Evaluación Avanzada de Eficiencia Relativa, Análisis de Pares y Geometría de Portafolios mediante Programación Lineal Estocástica**

Este Jupyter Notebook es **completamente autónomo y reproducible**. Al ejecutar sus celdas, descargará los datos históricos brutos del ciclo 2020-2025 directamente desde Yahoo Finance, procesará los features de riesgo (Volatilidad y Drawdown) y los retornos (CAGR), resolverá matricialmente la Frontera de Eficiencia de Banker, Charnes y Cooper (BCC), contrastará los hallazgos contra una Optimización Estocástica de Markowitz (MVO) y finalmente rankeará los mejores activos con el ratio de Súper-Eficiencia de Andersen & Petersen.
"""

# Code cell 1
code_data = """# 1. Configuración, Parámetros y Descarga de Datos (yFinance)
import pandas as pd
import numpy as np
import yfinance as yf
from scipy.optimize import linprog
import scipy.optimize as sco
import matplotlib.pyplot as plt
import seaborn as sns

# Configuraciones Globales
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("notebook")

START_DATE = '2020-01-01'
END_DATE = '2025-12-31'
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04

# Universo de 69 activos de Megacap/Midcap Tech (Miembros estáticos del XLK)
TICKERS = [
    'AAPL', 'ACN', 'ADBE', 'ADI', 'ADSK', 'AKAM', 'AMAT', 'AMD', 'ANET', 'APH', 
    'APP', 'AVGO', 'CDNS', 'CDW', 'CIEN', 'CRM', 'CRWD', 'CSCO', 'CTSH', 'DDOG', 
    'DELL', 'EPAM', 'FFIV', 'FICO', 'FSLR', 'FTNT', 'GDDY', 'GEN', 'GLW', 'HPE', 
    'HPQ', 'IBM', 'INTC', 'INTU', 'IT', 'JNPR', 'KEYS', 'KLAC', 'LRCX', 'MCHP', 
    'MPWR', 'MSFT', 'MSI', 'MU', 'NOW', 'NTAP', 'NVDA', 'NXPI', 'ON', 'ORCL', 
    'PANW', 'PLTR', 'PTC', 'QCOM', 'ROP', 'SMCI', 'SNPS', 'STX', 'SWKS', 'TDY', 
    'TEL', 'TER', 'TRMB', 'TXN', 'TYL', 'VRSN', 'WDAY', 'WDC', 'ZBRA'
]

print(f"Descargando cotizaciones históricas ({START_DATE} a {END_DATE}) para {len(TICKERS)} activos...")
data = yf.download(TICKERS, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)['Close']
data.dropna(how='all', inplace=True)
data.ffill(inplace=True)

print("Precios brutos descargados exitosamente. Vista previa:")
display(data.tail())
"""

# Markdown 2
md_features = """## 2. Ingeniería de Features (Inputs & Outputs Estocásticos)
Calcularemos las variables necesarias para el motor DEA:
* **Inputs (Por minimizar):** Riesgo de cola (Maximum Drawdown) y Riesgo diario (Volatilidad Anualizada).
* **Output (Por maximizar):** Tasa de Retorno Compuesto (CAGR), con un factor de traslación técnica para evitar números negativos.
"""

code_features = """# 2. Ingeniería de Variables
def calculate_drawdown(series):
    roll_max = series.cummax()
    drawdown = series / roll_max - 1.0
    return abs(drawdown.min())

returns = data.pct_change().dropna(how='all')
volatilities = returns.std() * np.sqrt(TRADING_DAYS)
max_drawdowns = data.apply(calculate_drawdown)

cagrs = {}
for t in data.columns:
    series = data[t].dropna()
    if len(series) < TRADING_DAYS: continue
    years = (series.index[-1] - series.index[0]).days / 365.25
    cagrs[t] = (series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1

cagr_series = pd.Series(cagrs)

# Matriz de Features
features = pd.DataFrame({
    'Volatility_Input': volatilities,
    'MaxDrawdown_Input': max_drawdowns,
    'Return_Output_Raw': cagr_series
}).dropna()

# Traslación de Positividad (Requisito para Vectores Lineales DEA)
c_buffer = 0.05
min_cagr = features['Return_Output_Raw'].min()
offset = abs(min_cagr) + c_buffer if min_cagr < 0 else c_buffer
features['Return_Output'] = features['Return_Output_Raw'] + offset

print("Features (Inputs/Outputs) computados para cada unidad:")
display(features.head())
"""

# Markdown 3
md_dea = """## 3. Modelo Matemático: DEA Output-Oriented BCC
Se resuelve el problema primal optimizando un vector hiperplano mediante la función objetivo `-phi`.
"""

code_dea = """# 3. Solver de Programación Lineal Dual (BCC Modelo)
inputs = features[['Volatility_Input', 'MaxDrawdown_Input']].values.T
outputs = features[['Return_Output']].values.T

N = features.shape[0]
M = inputs.shape[0]
S = outputs.shape[0]
tickers_list = features.index.tolist()

results_list = []

for k in range(N):
    x_0 = inputs[:, k]
    y_0 = outputs[:, k]
    
    c = np.zeros(N + 1)
    c[0] = -1.0 # Minimizar -phi (Maximizar phi)
    
    A_ub_inputs = np.zeros((M, N + 1))
    A_ub_inputs[:, 1:] = inputs
    b_ub_inputs = x_0
    
    A_ub_outputs = np.zeros((S, N + 1))
    for j in range(S):
        A_ub_outputs[j, 0] = y_0[j]
        A_ub_outputs[j, 1:] = -outputs[j, :]
    b_ub_outputs = np.zeros(S)
    
    A_ub = np.vstack([A_ub_inputs, A_ub_outputs])
    b_ub = np.concatenate([b_ub_inputs, b_ub_outputs])
    
    A_eq = np.zeros((1, N + 1))
    A_eq[0, 1:] = 1.0 # Rendimientos Variables a Escala
    b_eq = np.array([1.0])
    
    bounds = [(1.0, None)] + [(0.0, None)] * N
    
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    
    if res.success:
        phi = res.x[0]
        lambdas = res.x[1:]
        efficiency = 1.0 / phi
        peers_indices = np.where((lambdas > 1e-4))[0]
        peers = [tickers_list[idx] for idx in peers_indices if idx != k]
        
        results_list.append({
            'Ticker': tickers_list[k],
            'Efficiency': efficiency,
            'Is_Efficient': efficiency >= 0.9999,
            'Peers': ", ".join(peers)
        })

dea_results = pd.DataFrame(results_list).set_index('Ticker')
df = features.join(dea_results)

print("El Panteón DEA: Nodos 100% Eficientes (Frontera del Mercado)")
elite_base = df[df['Is_Efficient'] == True].sort_values(by='Volatility_Input')
display(elite_base[['Efficiency', 'Volatility_Input', 'Return_Output_Raw']])
"""

# Markdown 4
md_plot = """## 4. Visualización de la Frontera Geométria y Línea de Tangencia"""

code_plot = """# 4. Frontera eficiente BCC
efficient = df[df['Is_Efficient'] == True].sort_values(by='Volatility_Input')
inefficient = df[df['Is_Efficient'] == False]

plt.figure(figsize=(14, 8))

plt.scatter(inefficient['Volatility_Input'], inefficient['Return_Output_Raw'], 
            c='gray', alpha=0.4, label='Acciones Ineficientes', s=60)

plt.plot(efficient['Volatility_Input'], efficient['Return_Output_Raw'], 
         color='forestgreen', linestyle='-', linewidth=2.5, label='Frontera BCC')
plt.scatter(efficient['Volatility_Input'], efficient['Return_Output_Raw'], 
            c='forestgreen', marker='^', s=200, edgecolor='black', label='Nodos 100% Eficientes')

for idx, row in efficient.iterrows():
    plt.annotate(idx, (row['Volatility_Input'], row['Return_Output_Raw'] + 0.02), 
                 fontsize=11, weight='bold', color='darkgreen')

print("Generando Gráfico...")
plt.title('Data Envelopment Analysis (DEA): Frontera Eficiente Sector Tecnológico (2020-2025)', fontsize=16)
plt.xlabel('Riesgo (Volatilidad Anualizada σ)', fontsize=14)
plt.ylabel('Retorno (CAGR Crudo)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper left')
plt.show()
"""

# Markdown 5
md_markowitz = """## 5. Simbiosis Dinámica: Markowitz (MVO) vs DEA
Acoplaremos el Motor Tradicional de Carteras de Varianza Media para verificar si corrobora los nodos elitistas de nuestro análisis Envolvente.
"""

code_markowitz = """# 5. Markowitz Optimization
expected_returns = df['Return_Output_Raw']
cov_matrix = returns.cov() * TRADING_DAYS

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def portfolio_return(weights, expected_returns):
    return np.sum(expected_returns * weights)

def neg_sharpe(weights):
    p_ret = portfolio_return(weights, expected_returns.values)
    p_vol = portfolio_volatility(weights, cov_matrix.values)
    if p_vol == 0: return 0
    return -(p_ret - RISK_FREE_RATE) / p_vol

num_assets = len(expected_returns)
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0.0, 1.0) for asset in range(num_assets))
guess = num_assets * [1. / num_assets,]

res_sharpe = sco.minimize(neg_sharpe, guess, method='SLSQP', bounds=bounds, constraints=constraints)
opt_weights = res_sharpe.x

weights_df = pd.DataFrame({'Ticker': df.index, 'Weight': opt_weights})
weights_df = weights_df[weights_df['Weight'] > 0.005].sort_values(by='Weight', ascending=False)

print("Pesos del Portafolio Tangente (Maximum Sharpe) -> La máquina seleccionó:")
display(weights_df['Weight'].apply(lambda x: f"{x:.2%}").to_frame().join(weights_df.set_index('Ticker')[[]], how='right'))

# Plot Contraste
plt.figure(figsize=(14, 8))
volatilities_s = pd.Series({t: np.sqrt(cov_matrix.loc[t, t]) for t in df.index})
plt.scatter(volatilities_s, expected_returns, c='gainsboro', s=70, label='Universo')

# Trazar Nodos DEA
plt.plot(efficient['Volatility_Input'], efficient['Return_Output_Raw'], color='forestgreen', linestyle='--', linewidth=2, label='Frontera DEA')
plt.scatter(efficient['Volatility_Input'], efficient['Return_Output_Raw'], marker='^', color='forestgreen', s=200, edgecolor='black', zorder=4)

ms_ret = portfolio_return(opt_weights, expected_returns.values)
ms_vol = portfolio_volatility(opt_weights, cov_matrix.values)
plt.scatter(ms_vol, ms_ret, marker='*', color='gold', s=600, edgecolor='black', zorder=5, label='Portafolio Óptimo Markowitz (Híbrido)')

plt.title('Contraste Estructural: Markowitz vs DEA (2020-2025)', fontsize=16, weight='bold')
plt.xlabel('Riesgo (σ)', fontsize=14)
plt.ylabel('Retorno (CAGR)', fontsize=14)
plt.grid(True, linestyle=':')
plt.legend()
plt.show()
"""

# Markdown 6
md_super = """## 6. Súper-Eficiencia: El Desempate Restringido de Andersen & Petersen
Para aislar y rankear a los activos calificados del élite `1.0`, los "retiramos" del modelo y forzamos al resto de pares intentando duplicar sus capacidades.
"""

code_super = """# 6. Modelo Andersen Petersen (Súper-Eficiencia)
results_super = []

for k in range(N):
    x_0 = inputs[:, k]
    y_0 = outputs[:, k]
    
    inputs_no_k = np.delete(inputs, k, axis=1)
    outputs_no_k = np.delete(outputs, k, axis=1)
    
    c = np.zeros(N)
    c[0] = -1.0 # Minimizar -phi
    
    A_ub_inputs = np.zeros((M, N))
    A_ub_inputs[:, 1:] = inputs_no_k
    b_ub_inputs = x_0
    
    A_ub_outputs = np.zeros((S, N))
    for j in range(S):
        A_ub_outputs[j, 0] = y_0[j]
        A_ub_outputs[j, 1:] = -outputs_no_k[j, :]
    b_ub_outputs = np.zeros(S)
    
    A_ub = np.vstack([A_ub_inputs, A_ub_outputs])
    b_ub = np.concatenate([b_ub_inputs, b_ub_outputs])
    
    A_eq = np.zeros((1, N))
    A_eq[0, 1:] = 1.0 # Sum(lambda) = 1
    b_eq = np.array([1.0])
    
    bounds = [(0.0, None)] + [(0.0, None)] * (N - 1)
    
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    
    if res.success:
        phi = res.x[0]
        eff_super = 1.0 / phi if phi > 0 else np.inf
    else:
        eff_super = np.inf
        
    results_super.append({'Ticker': tickers_list[k], 'Super_Efficiency': eff_super})

df_super = pd.DataFrame(results_super)
elite_tickers = df[df['Is_Efficient'] == True].index.tolist()
df_elite = df_super[df_super['Ticker'].isin(elite_tickers)].sort_values(by='Super_Efficiency', ascending=False)

print("Ranking Categórico de la Élite Tecnológica (>1.0 = Invulnerable al Reemplazo Lineal):")
display(df_elite)
"""

nb.cells = [
    nbf.v4.new_code_cell(code_setup),
    nbf.v4.new_markdown_cell(md_intro),
    nbf.v4.new_code_cell(code_data),
    nbf.v4.new_markdown_cell(md_features),
    nbf.v4.new_code_cell(code_features),
    nbf.v4.new_markdown_cell(md_dea),
    nbf.v4.new_code_cell(code_dea),
    nbf.v4.new_markdown_cell(md_plot),
    nbf.v4.new_code_cell(code_plot),
    nbf.v4.new_markdown_cell(md_markowitz),
    nbf.v4.new_code_cell(code_markowitz),
    nbf.v4.new_markdown_cell(md_super),
    nbf.v4.new_code_cell(code_super)
]

notebook_path = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'DEA_Analysis.ipynb')
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"El Jupyter Notebook ha sido regeneado en modalidad fully reproducible en {notebook_path}")
