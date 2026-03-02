import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# File Paths
TICKERS_FILE = os.path.join(DATA_DIR, 'tickers_list.csv')
RAW_DATA_FILE = os.path.join(DATA_DIR, 'raw_prices.csv')
FEATURES_FILE = os.path.join(DATA_DIR, 'dea_features.csv')
RESULTS_FILE = os.path.join(DATA_DIR, 'dea_results.csv')
PLOT_FILE = os.path.join(DATA_DIR, 'dea_frontier.png')

# Model Parameters
START_DATE = '2020-01-01'
END_DATE = '2025-12-31'
TRADING_DAYS = 252
EXCLUDE_TICKERS = ['SNDK', '^GSPC', '^TNX', 'XLK']
RISK_FREE_RATE = 0.04
