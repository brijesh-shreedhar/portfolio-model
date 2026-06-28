# 📊 Personal Portfolio Model

A Python-based quantitative portfolio model built to screen, backtest,
and optimize a personally constructed stock portfolio using real market data.

## 🗂️ Project Structure

| File | Purpose |
|---|---|
| `portfolio.py` | Defines tickers, fetches live price data, calculates returns |
| `optimize.py` | Runs Efficient Frontier optimization to find ideal weights |
| `visualize.py` | Generates all charts (allocation, returns, drawdowns, correlation) |
| `main.py` | Entry point — runs the full pipeline end to end |

## 🧱 Portfolio Buckets

| Bucket | Tickers | Backtest Window |
|---|---|---|
| 🏦 Blue Chip | AAPL, MSFT, JPM, V | 3 Years |
| 🤖 AI / Semiconductors | NVDA, AVGO, AMD, ASML, TSM | 5 Years |
| 🚀 Growth | PLTR, CRWD, NET, AXON, MELI | 5 Years |
| 🪨 Value | BRK-B, CVX, UNH, LOW | 3 Years |

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/portfolio-model.git
cd portfolio-model

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # Mac

# Install dependencies
pip install -r requirements.txt

# Run the model
python main.py
```

## 📈 What It Produces

- Per-stock risk/return metrics (Sharpe ratio, max drawdown, volatility)
- Cumulative return chart per bucket
- Efficient Frontier plot with optimal portfolio marked
- Correlation heatmap across all holdings
- Max drawdown chart
- Excel export of optimal weights and metrics

## ⚠️ Disclaimer

This model is for **educational and research purposes only**.
It is not financial advice. Past performance does not guarantee future results.
Always consult a licensed financial advisor before making investment decisions.

## 🛠️ Built With

- [yfinance](https://github.com/ranaroussi/yfinance) — Live market data
- [PyPortfolioOpt](https://pyportfolioopt.readthedocs.io/) — Portfolio optimization
- [Matplotlib](https://matplotlib.org/) / [Seaborn](https://seaborn.pydata.org/) — Visualization
- [Pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) — Data processing