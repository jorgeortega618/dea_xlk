import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

import config

def plot_frontier():
    if not os.path.exists(config.FEATURES_FILE) or not os.path.exists(config.RESULTS_FILE):
        print("Missing required files.")
        return
        
    features = pd.read_csv(config.FEATURES_FILE, index_col=0)
    results = pd.read_csv(config.RESULTS_FILE, index_col='Ticker')
    
    df = features.join(results)
    
    # Simple 2D plot: Volatility vs Return
    plt.figure(figsize=(12, 8))
    
    # Plot inefficient
    # We dropna just in case
    df_clean = df.dropna(subset=['Is_Efficient'])
    inefficient = df_clean[df_clean['Is_Efficient'] == False]
    plt.scatter(inefficient['Volatility_Input'], inefficient['Return_Output'], c='gray', alpha=0.5, label='Inefficient')
    
    # To avoid clutter, we only annotate some inefficient ones or none
    # We just let them be gray dots.
    
    # Plot efficient
    efficient = df_clean[df_clean['Is_Efficient'] == True].copy()
    
    # Sort by risk to draw the frontier line correctly
    efficient = efficient.sort_values(by='Volatility_Input')
    
    # Trazar la línea curva de la frontera eficiente conectando los nodos
    plt.plot(efficient['Volatility_Input'], efficient['Return_Output'], color='green', linestyle='-', linewidth=2, alpha=0.7, label='Línea de Frontera (BCC)')
    
    plt.scatter(efficient['Volatility_Input'], efficient['Return_Output'], c='green', marker='^', s=150, label='Nodos Eficientes')
    for idx, row in efficient.iterrows():
        plt.annotate(idx, (row['Volatility_Input'], row['Return_Output']), fontsize=10, weight='bold', color='darkgreen')
        
    # Calcular y trazar la Tangente del Portafolio (Capital Allocation Line)
    # Asumimos un Risk-Free Rate del 4%, pero hay que ajustarlo por cualquier translación hecha en engineering
    # Vamos a buscar dinámicamente el valor mínimo real de retorno para ver la translación aproximada
    # O simplemente calculamos el Sharpe ratio relativo a la tasa libre de riesgo rf_adj
    rf_base = config.RISK_FREE_RATE
    # Estimamos la traslación buscando el mínimo retorno original si hubiese (aquí lo aproximamos o usamos 0.04 directo)
    # Para ser robustos en el plot, calculamos el punto de Sharpe Ratio Maximo dentro de los eficientes
    # Sharpe = (Return - Rf) / Volatility
    # Usaremos el Rf visual que esté en la base del eje Y
    rf_visual = min(df_clean['Return_Output'].min() * 0.5, rf_base) 
    
    efficient['Sharpe'] = (efficient['Return_Output'] - rf_visual) / efficient['Volatility_Input']
    tangent_portfolio = efficient.loc[efficient['Sharpe'].idxmax()]
    
    # Dibujar la línea tangente
    # X va desde 0 hasta el máximo riesgo en el plot
    max_vol = df_clean['Volatility_Input'].max() * 1.1
    tangent_x = np.array([0, max_vol])
    tangent_y = rf_visual + tangent_portfolio['Sharpe'] * tangent_x
    
    plt.plot(tangent_x, tangent_y, color='red', linestyle='--', linewidth=2, label=f'Línea Tangente (Portafolio Óptimo: {tangent_portfolio.name})')
    # Anotar Rf
    plt.scatter(0, rf_visual, color='red', s=100, marker='o')
    plt.annotate('Rf (Tasa Libre de Riesgo)', (0.01, rf_visual), color='red', fontsize=10)

    
    plt.title('DEA BCC Output-Oriented: Frontera Eficiente y Línea Tangente (CAL)')
    plt.xlabel('Riesgo (Volatilidad Anualizada)')
    plt.ylabel('Retorno Ajustado (Output)')
    # Limitar eje X para no tener un gap inmenso desde 0 pero mostrar el Rf
    plt.xlim(left=0, right=df_clean['Volatility_Input'].max() * 1.05)
    plt.ylim(bottom=rf_visual * 0.8)
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.savefig(config.PLOT_FILE)
    print(f"Plot saved to {config.PLOT_FILE}")

if __name__ == "__main__":
    plot_frontier()
