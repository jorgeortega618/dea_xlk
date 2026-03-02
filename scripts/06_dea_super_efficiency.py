import pandas as pd
import numpy as np
import os
from scipy.optimize import linprog
import matplotlib.pyplot as plt
import seaborn as sns
import config

RESULTS_FILE = os.path.join(config.DATA_DIR, 'dea_super_efficiency.csv')
PLOT_FILE = os.path.join(config.DATA_DIR, 'dea_super_efficiency_bar.png')

def run_super_efficiency():
    print("Calculando Ranking de Súper-Eficiencia (Andersen & Petersen)...")
    if not os.path.exists(config.FEATURES_FILE):
        print("Missing features.")
        return
        
    features = pd.read_csv(config.FEATURES_FILE, index_col=0)
    inputs = features[['Volatility_Input', 'MaxDrawdown_Input']].values.T
    outputs = features[['Return_Output']].values.T
    
    N = features.shape[0]
    M = inputs.shape[0]
    S = outputs.shape[0]
    tickers = features.index.tolist()
    
    results = []
    
    for k in range(N):
        x_0 = inputs[:, k]
        y_0 = outputs[:, k]
        
        inputs_no_k = np.delete(inputs, k, axis=1)
        outputs_no_k = np.delete(outputs, k, axis=1)
        
        c = np.zeros(N)
        c[0] = -1.0 # Maximize phi (Minimize -phi)
        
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
        A_eq[0, 1:] = 1.0 # Sum(lambda) = 1 (BCC)
        b_eq = np.array([1.0])
        
        # bounds para super eficiencia: phi > 0
        bounds = [(0.0, None)] + [(0.0, None)] * (N - 1)
        
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
        
        if res.success:
            phi = res.x[0]
            efficiency = 1.0 / phi if phi > 0 else np.inf
        else:
            # En VRS la infeasibilidad en súper eficiencia ocurre cuando la DMU está fuera
            # del cono convexo de las restantes (ej: tiene el Input más bajo absoluto)
            efficiency = np.inf
            
        results.append({'Ticker': tickers[k], 'Super_Efficiency': efficiency})
        
    df_res = pd.DataFrame(results).sort_values(by='Super_Efficiency', ascending=False)
    df_res.to_csv(RESULTS_FILE, index=False)
    
    # Hacer gráfico solo de los 100% eficientes base
    dea_base = pd.read_csv(config.RESULTS_FILE)
    efficient_tickers = dea_base[dea_base['Is_Efficient'] == True]['Ticker'].tolist()
    
    df_eff = df_res[df_res['Ticker'].isin(efficient_tickers)].copy()
    
    plt.figure(figsize=(10, 6))
    sns.set_context("notebook")
    
    # Manejar el infinito: le asignamos el máximo numérico + 20%
    MAX_VAL = df_eff[df_eff['Super_Efficiency'] != np.inf]['Super_Efficiency'].max()
    if pd.isna(MAX_VAL):
        MAX_VAL = 2.0
    cap = MAX_VAL * 1.2
    
    plot_vals = []
    labels = []
    
    for _, row in df_eff.iterrows():
        if row['Super_Efficiency'] == np.inf:
            plot_vals.append(cap)
            labels.append(f"{row['Ticker']} (∞ Dominancia Absoluta)")
        else:
            plot_vals.append(row['Super_Efficiency'])
            labels.append(f"{row['Ticker']} ({row['Super_Efficiency']:.2f})")
            
    # Asignar la Data modificada para el gráfico
    df_eff['Plot_Val'] = plot_vals
    df_eff.sort_values(by='Plot_Val', ascending=False, inplace=True)
    
    ax = sns.barplot(x=df_eff['Plot_Val'], y=df_eff['Ticker'], hue=df_eff['Ticker'], legend=False, palette='mako')
    
    plt.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='100% Umbral de Eficiencia Regular')
    
    for i, p in enumerate(ax.patches):
        width = p.get_width()
        val = df_eff.iloc[i]['Super_Efficiency']
        text = '∞ INALCANZABLE' if val == np.inf else f"{val:.3f}"
        plt.text(width + 0.05, p.get_y() + p.get_height()/2. + 0.1, text, ha="left", color='black', weight='bold')

    plt.title('Súper-Eficiencia DEA (Andersen & Petersen): Ranking de la Élite', fontsize=15, weight='bold')
    plt.xlabel('Score de Súper-Eficiencia (>1.0 = Capacidad de resistir empeoramiento reteniendo la corona)', fontsize=12)
    plt.ylabel('Acciones Fundacionales', fontsize=12)
    plt.xlim(0, cap * 1.3)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_FILE)
    print(f"Grafico Tiers Elite Guardado en {PLOT_FILE}")
    print("\nRanking de la Elite DEA (>1.0 = Benchmark inigualable en alguna dimensión):")
    print(df_eff[['Ticker', 'Super_Efficiency']].to_string(index=False))

if __name__ == "__main__":
    run_super_efficiency()
