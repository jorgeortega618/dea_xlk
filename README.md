# Tech Sector Data Envelopment Analysis (DEA)

This repository contains a quantitative research pipeline implementing an Output-Oriented Data Envelopment Analysis (DEA) to evaluate the relative efficiency of technology sector stocks (XLK components).

The algorithm discovers the genuine "**Efficient Frontier**" strictly through empirical interactions (stock vs. stock) using Variable Returns to Scale (BCC model) to identify the optimal tradeoff between historical volatility (Inputs) and compounded returns (Outputs).

## Features
- **Data Extractor**: Downloads raw adjusted close prices using the `yfinance` API.
- **Quantitative Engineer**: Extracts Annualized Volatility, Maximum Drawdown, and Translatory CAGRs required for robust DEA optimization.
- **DEA Solver**: Leverages Linear Programming (`scipy.optimize`) to build the envelope, pinpoint efficiency scores, and identify "Peers" for inefficient stocks.
- **Visual Analytics**: Dynamic graphing for the Efficient Frontier and Capital Allocation Lines (CAL) to visualize optimal portolio structures (Sharpe-driven).
- **Notebook Generator**: Compiles an interactive Jupyter Notebook combining text (academic report) and executable graphs natively.

## Prerequisites & Installation
Ensure you have Python 3.9+ installed.

1. Clone or download this project.
2. Install the required pin-versioned dependencies via `pip`:
   ```bash
   pip install -r requirements.txt
   ```

## Pipeline Execution

The pipeline is completely modular. You can execute each script sequentially from the project root:

```bash
# 1. Download price data
python scripts/01_data_loader.py

# 2. Compute DEA variables (Inputs/Outputs)
python scripts/02_feature_engineering.py

# 3. Solve Linear Programming equations and get Efficiency %
python scripts/03_dea_solver.py

# 4. Generate the 2D frontier graph
python scripts/04_analyze_results.py
```

### Full analysis run:
If you are on strictly Windows PowerShell or Unix, you can pipe the execution:
```bash
python scripts/01_data_loader.py ; python scripts/02_feature_engineering.py ; python scripts/03_dea_solver.py ; python scripts/04_analyze_results.py
```

## Exploratory Output (Jupyter Notebook)

A script is provided to automatically compile a professional Jupyter Notebook with your generated data:

```bash
python scripts/99_generate_notebook.py
```
This will create `notebooks/DEA_Analysis.ipynb` where you can execute blocks to get interactive tabular datasets and visual aesthetics regarding the efficiency structure of the American tech market.

## Project Structure
``` 
xlk_project/
│
├── data/                    # Generated CSVs and PNGs (raw_prices, features, results)
│   └── tickers_list.csv     # Master list of tickers (Universe)
│
├── docs/                    # Methodologies & academic papers (Markdown)
├── notebooks/               # Compiled Jupyter outputs
│
├── scripts/                 
│   ├── config.py                  # Central configuration (Constants & Settings)
│   ├── 01_data_loader.py          # yfinance abstraction
│   ├── 02_feature_engineering.py  # Statistics creation
│   ├── 03_dea_solver.py           # Linear Programming
│   ├── 04_analyze_results.py      # Plot generation
│   └── 99_generate_notebook.py    # .ipynb builder
│
└── README.md
└── requirements.txt
```
