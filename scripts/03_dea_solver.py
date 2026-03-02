import pandas as pd
import numpy as np
import os
from scipy.optimize import linprog

import config

def solve_dea_output_bcc():
    if not os.path.exists(config.FEATURES_FILE):
        raise FileNotFoundError(f"{config.FEATURES_FILE} not found. Run 02_feature_engineering.py first.")

    features = pd.read_csv(config.FEATURES_FILE, index_col=0)
    
    # Separate Inputs and Outputs
    inputs = features[['Volatility_Input', 'MaxDrawdown_Input']].values.T  # Shape: (M, N)
    outputs = features[['Return_Output']].values.T  # Shape: (S, N)
    
    N = features.shape[0] # Number of DMUs (Tickers)
    M = inputs.shape[0]  # Number of Inputs
    S = outputs.shape[0] # Number of Outputs
    
    tickers = features.index.tolist()
    
    results = []
    
    print(f"Running Output-Oriented BCC DEA Model for {N} tickers...")
    
    # We solve a linear program for each DMU (Ticker)
    for k in range(N):
        x_0 = inputs[:, k]
        y_0 = outputs[:, k]
        
        # c: Minimize -phi -> c = [-1, 0, 0, ..., 0]
        c = np.zeros(N + 1)
        c[0] = -1.0
        
        # Inequality Constraints: A_ub @ v <= b_ub
        # 1. X * lambda <= x_0  ==>  0*phi + X * lambda <= x_0
        A_ub_inputs = np.zeros((M, N + 1))
        # Since phi is first col, set lambdas from col 1...N
        A_ub_inputs[:, 1:] = inputs
        b_ub_inputs = x_0
        
        # 2. Y * lambda >= phi * y_0  ==>  y_0 * phi - Y * lambda <= 0
        A_ub_outputs = np.zeros((S, N + 1))
        for j in range(S):
            A_ub_outputs[j, 0] = y_0[j]
            A_ub_outputs[j, 1:] = -outputs[j, :]
        b_ub_outputs = np.zeros(S)
        
        A_ub = np.vstack([A_ub_inputs, A_ub_outputs])
        b_ub = np.concatenate([b_ub_inputs, b_ub_outputs])
        
        # Equality Constraint: sum(lambda) == 1 (BCC Condition)
        A_eq = np.zeros((1, N + 1))
        A_eq[0, 1:] = 1.0
        b_eq = np.array([1.0])
        
        # Bounds: phi >= 1, lambda >= 0
        bounds = [(1.0, None)] + [(0.0, None)] * N
        
        # Solve
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
        
        if res.success:
            phi = res.x[0]
            lambdas = res.x[1:]
            
            # Efficiency score in output-oriented models is usually represented as 1 / phi 
            # where phi >= 1. If phi = 1, Efficiency = 100%. If phi = 1.25, Efficiency = 80%.
            efficiency = 1.0 / phi
            
            # Identify Peers (lambda > 1e-4) excluding self
            peers_indices = np.where((lambdas > 1e-4))[0]
            peers = [tickers[idx] for idx in peers_indices if idx != k]
            
            results.append({
                'Ticker': tickers[k],
                'Efficiency': efficiency,
                'Phi': phi,
                'Is_Efficient': efficiency >= 0.9999,
                'Peers': ', '.join(peers) if peers else 'Self'
            })
        else:
            print(f"Failed to solve for {tickers[k]}")
            results.append({
                'Ticker': tickers[k],
                'Efficiency': np.nan,
                'Phi': np.nan,
                'Is_Efficient': False,
                'Peers': ''
            })

    results_df = pd.DataFrame(results)
    
    # Sort by efficiency descending
    results_df = results_df.sort_values(by='Efficiency', ascending=False)
    
    results_df.to_csv(config.RESULTS_FILE, index=False)
    print(f"Results saved to {config.RESULTS_FILE}")
    print("\nTop Efficient Tickers:")
    print(results_df[results_df['Is_Efficient']].head(20))

if __name__ == "__main__":
    solve_dea_output_bcc()
