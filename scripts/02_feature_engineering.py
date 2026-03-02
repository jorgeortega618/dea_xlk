import pandas as pd
import numpy as np
import os

import config

def calculate_max_drawdown(series):
    roll_max = series.cummax()
    drawdown = series / roll_max - 1.0
    return abs(drawdown.min()) # Positive number to reflect risk (input)

def engineer_features():
    if not os.path.exists(config.RAW_DATA_FILE):
        raise FileNotFoundError(f"{config.RAW_DATA_FILE} not found. Run 01_data_loader.py first.")

    # Load raw prices
    # Note: top row is tickers, index is date. 
    # yfinance sometimes saves multiindex if multiple columns were requested, 
    # but here we selected ['Close'] so it should be simple.
    df = pd.read_csv(config.RAW_DATA_FILE, index_col=0, parse_dates=True, header=[0, 1] if isinstance(pd.read_csv(config.RAW_DATA_FILE, nrows=2).columns, pd.MultiIndex) else 0)
    
    # Clean possible MultiIndex resulting from yfinance 
    if isinstance(df.columns, pd.MultiIndex):
        # usually 0 is 'Close' and 1 is tickers
        df.columns = df.columns.get_level_values(1)

    # Some columns might just be "Ticker" string if headers got weird, let's ensure it's clean
    if 'Ticker' in df.columns:
        df.drop('Ticker', axis=1, inplace=True)

    df.dropna(how='all', inplace=True)
    
    # Forward fill missing daily data
    df.ffill(inplace=True)

    # Calculate daily returns
    daily_returns = df.pct_change().dropna(how='all')
    
    # Feature calculations
    TRADING_DAYS = config.TRADING_DAYS
    
    # Outputs (Maximize)
    # Annualized return (CAGR)
    cagr = {}
    ann_volatility = {}
    max_dd = {}

    for col in df.columns:
        series = df[col].dropna()
        if len(series) < 252:
            continue
            
        start_price = series.iloc[0]
        end_price = series.iloc[-1]
        
        # Guard against zero start price
        if start_price <= 0:
            continue
            
        years = (series.index[-1] - series.index[0]).days / 365.25
        if years <= 0:
            continue
            
        cagr[col] = (end_price / start_price) ** (1 / years) - 1
        
        # Inputs (Minimize)
        ret_series = series.pct_change().dropna()
        ann_volatility[col] = ret_series.std() * np.sqrt(TRADING_DAYS)
        max_dd[col] = calculate_max_drawdown(series)

    # Combine into a single DataFrame
    features = pd.DataFrame({
        'Return_Output': pd.Series(cagr),
        'Volatility_Input': pd.Series(ann_volatility),
        'MaxDrawdown_Input': pd.Series(max_dd)
    })

    # Drop any instruments that have NaNs
    features.dropna(inplace=True)
    
    # DEA requires strict positive outputs and inputs
    # Handle negative returns (Output)
    min_return = features['Return_Output'].min()
    if min_return <= 0:
        translation = abs(min_return) + 0.05  # buffer robust
        features['Return_Output'] = features['Return_Output'] + translation
        print(f"Applied translation of {translation:.4f} to Return_Output to ensure positivity.")

    # Handle tiny/zero inputs
    features['Volatility_Input'] = features['Volatility_Input'].clip(lower=0.001)
    features['MaxDrawdown_Input'] = features['MaxDrawdown_Input'].clip(lower=0.001)

    features.to_csv(config.FEATURES_FILE)
    print(f"Features saved to {config.FEATURES_FILE}")

if __name__ == "__main__":
    engineer_features()
