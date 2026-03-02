import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as sco
import os
import config

RESULTS_FILE = os.path.join(config.DATA_DIR, 'markowitz_weights.csv')
PLOT_FILE = os.path.join(config.DATA_DIR, 'markowitz_vs_dea.png')

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def portfolio_return(weights, expected_returns):
    return np.sum(expected_returns * weights)

def min_volatility_for_target(target_return, expected_returns, cov_matrix):
    num_assets = len(expected_returns)
    args = (cov_matrix,)
    constraints = ({'type': 'eq', 'fun': lambda x: portfolio_return(x, expected_returns) - target_return},
                   {'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for asset in range(num_assets))
    
    guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(portfolio_volatility, guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def optimize_max_sharpe(expected_returns, cov_matrix, risk_free_rate):
    num_assets = len(expected_returns)
    
    def neg_sharpe(weights):
        p_ret = portfolio_return(weights, expected_returns)
        p_vol = portfolio_volatility(weights, cov_matrix)
        # Avoid division by zero
        if p_vol == 0: return 0
        return -(p_ret - risk_free_rate) / p_vol
        
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for asset in range(num_assets))
    guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(neg_sharpe, guess, method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def run_markowitz():
    print("Loading data for Markowitz Optimization...")
    if not os.path.exists(config.RAW_DATA_FILE):
        print(f"Error: {config.RAW_DATA_FILE} not found.")
        return
        
    df = pd.read_csv(config.RAW_DATA_FILE, index_col=0, parse_dates=True, header=[0, 1] if isinstance(pd.read_csv(config.RAW_DATA_FILE, nrows=2).columns, pd.MultiIndex) else 0)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(1)
    if 'Ticker' in df.columns:
        df.drop('Ticker', axis=1, inplace=True)
        
    df.dropna(how='all', inplace=True)
    df.ffill(inplace=True)
    
    returns = df.pct_change().dropna(how='all')
    
    # Calculate CAGR to match DEA's Return logic
    cagr = {}
    for col in df.columns:
        series = df[col].dropna()
        if len(series) < 252: continue
        start_price = series.iloc[0]
        end_price = series.iloc[-1]
        if start_price <= 0: continue
        years = (series.index[-1] - series.index[0]).days / 365.25
        if years <= 0: continue
        cagr[col] = (end_price / start_price) ** (1 / years) - 1
        
    expected_returns = pd.Series(cagr)
    
    # Load DEA features to ensure same universe and same indexing
    dea_features = pd.read_csv(config.FEATURES_FILE, index_col=0)
    common_tickers = list(set(expected_returns.index).intersection(set(dea_features.index)))
    
    expected_returns = expected_returns[common_tickers]
    cov_matrix = returns[common_tickers].cov() * config.TRADING_DAYS
    
    # 1. Find Max Sharpe Portfolio
    print(f"Finding Maximum Sharpe Portfolio for {len(common_tickers)} assets...")
    max_sharpe_res = optimize_max_sharpe(expected_returns.values, cov_matrix.values, config.RISK_FREE_RATE)
    weights = max_sharpe_res.x
    
    ms_ret = portfolio_return(weights, expected_returns.values)
    ms_vol = portfolio_volatility(weights, cov_matrix.values)
    
    weights_df = pd.DataFrame({'Ticker': common_tickers, 'Weight': weights})
    weights_df = weights_df[weights_df['Weight'] > 0.005].sort_values(by='Weight', ascending=False)
    weights_df.to_csv(RESULTS_FILE, index=False)
    print("\n[Markowitz Max Sharpe] Ponderaciones Óptimas:")
    print(weights_df.to_string(index=False))
    print(f"Max Sharpe ESPERADO: Retorno={ms_ret:.2%}, Volatilidad={ms_vol:.2%}, Sharpe={(ms_ret - config.RISK_FREE_RATE)/ms_vol:.2f}\n")
    
    # 2. Generate Efficient Frontier line
    target_returns = np.linspace(expected_returns.min(), expected_returns.max(), 60)
    ef_vols = []
    ef_rets = []
    
    for tr in target_returns:
        res = min_volatility_for_target(tr, expected_returns.values, cov_matrix.values)
        if res.success:
            ef_vols.append(res.fun)
            ef_rets.append(tr)
            
    # Load DEA Results for comparison
    dea_results = pd.read_csv(config.RESULTS_FILE, index_col='Ticker')
    dea_efficient = dea_results[dea_results['Is_Efficient'] == True]
    
    plt.figure(figsize=(15, 10))
    
    # Plot individual stocks
    volatilities = pd.Series({t: np.sqrt(cov_matrix.loc[t, t]) for t in common_tickers})
    plt.scatter(volatilities, expected_returns, c='gainsboro', s=70, label='Individual Stocks (Universo XLK)')
    
    # Plot Markowitz EF
    plt.plot(ef_vols, ef_rets, color='navy', linestyle='-', linewidth=3, label='Frontera Eficiente Markowitz (Carteras Mixtas)')
    
    # Plot Max Sharpe Point
    plt.scatter(ms_vol, ms_ret, marker='*', color='gold', s=600, edgecolor='black', zorder=5, label='Portafolio Óptimo (Max Sharpe Markowitz)')
    
    # Highlight DEA Efficient Stocks
    dea_eff_vols = volatilities[dea_efficient.index.intersection(common_tickers)]
    dea_eff_rets = expected_returns[dea_efficient.index.intersection(common_tickers)]
    
    # Dibujar la línea de Unión de los Nodos DEA
    # Sort them by risk to connect them properly
    dea_nodes = pd.DataFrame({'Vol': dea_eff_vols, 'Ret': dea_eff_rets}).sort_values(by='Vol')
    plt.plot(dea_nodes['Vol'], dea_nodes['Ret'], color='forestgreen', linestyle='--', linewidth=2, label='Frontera DEA (BCC)')
    
    plt.scatter(dea_eff_vols, dea_eff_rets, marker='^', color='forestgreen', s=200, edgecolor='black', zorder=4, label='Nodos 100% Eficientes DEA')
    
    for t in dea_efficient.index.intersection(common_tickers):
        plt.annotate(t, (dea_eff_vols[t], dea_eff_rets[t] + 0.01), fontsize=11, weight='bold', color='darkgreen')
        
    for idx, row in weights_df.iterrows():
        t = row['Ticker']
        w = row['Weight']
        # if not already a DEA efficient stock, annotate it
        if t not in dea_efficient.index:
            plt.annotate(f"{t} ({w:.1%})", (volatilities[t], expected_returns[t] - 0.02), fontsize=10, color='navy')
        else:
            # Poner su peso dorado
            plt.annotate(f" {w:.1%} Peso", (volatilities[t]+0.015, expected_returns[t] - 0.01), fontsize=10, color='goldenrod', weight='bold')
    
    plt.title('Contraste Estructural: Optimización de Markowitz vs DEA (2020-2025)', fontsize=18, weight='bold')
    plt.xlabel('Riesgo (Volatilidad Anualizada σ)', fontsize=14)
    plt.ylabel('Retorno (Tasa de Crecimiento Compuesta Anual - CAGR)', fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.8)
    plt.legend(fontsize=12, loc='upper left')
    
    plt.xlim(left=0, right=max(volatilities) * 1.05)
    
    plt.tight_layout()
    plt.savefig(PLOT_FILE)
    print(f"Plot saved to {PLOT_FILE}")

if __name__ == "__main__":
    run_markowitz()
