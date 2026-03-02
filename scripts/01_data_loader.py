import pandas as pd
import yfinance as yf
import os

import config

def load_data():
    if not os.path.exists(config.TICKERS_FILE):
        raise FileNotFoundError(f"{config.TICKERS_FILE} not found.")

    # Load tickers
    df_tickers = pd.read_csv(config.TICKERS_FILE, sep=';')
    tickers = df_tickers['ticker'].dropna().tolist()
    
    # Excluir índices de mercado (^GSPC, ^TNX), el ETF ancla (XLK) y tickers con fallos de data (SNDK)
    tickers = [t for t in tickers if t not in config.EXCLUDE_TICKERS]
    
    print(f"Downloading data for {len(tickers)} pure tech stock tickers...")
    
    # Download data
    # Period: config.START_DATE to config.END_DATE. We download all at once.
    data = yf.download(tickers, start=config.START_DATE, end=config.END_DATE, auto_adjust=True)['Close']
    
    # Save raw data
    data.to_csv(config.RAW_DATA_FILE)
    print(f"Data saved to {config.RAW_DATA_FILE}")

if __name__ == "__main__":
    load_data()
