"""
portfolio.py
------------
Defines the portfolio universe, fetches live historical price data
from Yahoo Finance, and calculates key return/risk metrics per stock.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ── 1. PORTFOLIO UNIVERSE ──────────────────────────────────────────────────────
# Asymmetric backtest windows: 5yr for aggressive picks (captures full market
# cycle including 2022 crash), 3yr for stable picks (recent track record
# is more relevant for blue chips and value names)

PORTFOLIO = {
    "Blue Chip": {
        "tickers": ["AAPL", "MSFT", "JPM", "V"],
        "years": 3
    },
    "AI / Semiconductors": {
        "tickers": ["NVDA", "AVGO", "AMD", "ASML", "TSM"],
        "years": 5
    },
    "Growth": {
        "tickers": ["PLTR", "CRWD", "NET", "AXON", "MELI"],
        "years": 5
    },
    "Value": {
        "tickers": ["BRK-B", "CVX", "UNH", "LOW"],
        "years": 3
    }
}

# ── 2. FETCH LIVE PRICE DATA ───────────────────────────────────────────────────
def fetch_prices(tickers: list, years: int) -> pd.DataFrame:
    """
    Downloads split- and dividend-adjusted closing prices from Yahoo Finance.

    auto_adjust=True: Gives real-world total-return prices (most accurate).
    We use today's date dynamically so data is always current on each run.
    """
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=365 * years)

    print(f"\n📡 Fetching {years}-year data for: {tickers}")

    raw = yf.download(
        tickers     = tickers,
        start       = start_date.strftime("%Y-%m-%d"),
        end         = end_date.strftime("%Y-%m-%d"),
        auto_adjust = True,   # Split + dividend adjusted — always use this
        progress    = False
    )

    # yfinance returns MultiIndex columns when downloading multiple tickers
    # We only need the 'Close' price column
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        # Single ticker edge case — rename column to ticker name
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    # Remove rows where every column is NaN (non-trading days)
    prices.dropna(how="all", inplace=True)

    return prices


# ── 3. DAILY PERCENTAGE RETURNS ────────────────────────────────────────────────
def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Converts price series into daily % returns.
    Formula: (P_today / P_yesterday) - 1
    The first row is always NaN (no prior day exists), so we drop it.
    """
    return prices.pct_change().dropna()


# ── 4. CUMULATIVE RETURNS ──────────────────────────────────────────────────────
def compute_cumulative_returns(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Converts daily returns into a compounded growth curve.
    Starts at 1.0 — shows how $1 invested would have grown over time.
    Formula: cumulative product of (1 + daily_return)
    """
    return (1 + daily_returns).cumprod()


# ── 5. RISK / RETURN METRICS ───────────────────────────────────────────────────
def compute_metrics(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates four key metrics for every stock in the bucket:

    Annualized Return    — average yearly growth rate
    Annualized Volatility — yearly standard deviation of returns (risk proxy)
    Sharpe Ratio         — return earned per unit of risk taken
                           (higher is better; >1.0 is solid, >2.0 is excellent)
    Max Drawdown         — largest peak-to-trough decline (worst-case loss)

    Risk-free rate set to 5.25% — approximate Fed Funds rate.
    Update RISK_FREE_RATE below if rates change significantly.
    """
    RISK_FREE_RATE = 0.0525  # ~Fed Funds rate as of 2024-2025
    TRADING_DAYS   = 252     # Standard US market trading days per year

    metrics = {}

    for ticker in daily_returns.columns:
        r = daily_returns[ticker].dropna()

        # Annualized return: compounds daily mean return to yearly
        ann_return = (1 + r.mean()) ** TRADING_DAYS - 1

        # Annualized volatility: scales daily std dev to yearly
        ann_vol = r.std() * np.sqrt(TRADING_DAYS)

        # Sharpe ratio: excess return above risk-free rate per unit of risk
        sharpe = (ann_return - RISK_FREE_RATE) / ann_vol

        # Max drawdown: how far the stock fell from its peak at its worst point
        cumulative  = (1 + r).cumprod()
        rolling_max = cumulative.cummax()       # Running peak value
        drawdown    = (cumulative - rolling_max) / rolling_max
        max_dd      = drawdown.min()            # Most negative point = max loss

        metrics[ticker] = {
            "Annualized Return (%)":    round(ann_return * 100, 2),
            "Annualized Volatility (%)":round(ann_vol    * 100, 2),
            "Sharpe Ratio":             round(sharpe, 3),
            "Max Drawdown (%)":         round(max_dd * 100, 2)
        }

    # Transpose so rows = tickers, columns = metrics (easier to read)
    return pd.DataFrame(metrics).T


# ── 6. LOAD ALL BUCKETS ────────────────────────────────────────────────────────
def load_all_buckets() -> dict:
    """
    Master function: loops through every bucket, fetches prices,
    computes all metrics, and returns a structured dict.

    Returns:
        bucket_data = {
            "Blue Chip": {
                "prices":    DataFrame of adjusted close prices,
                "daily_ret": DataFrame of daily % returns,
                "cum_ret":   DataFrame of cumulative returns,
                "metrics":   DataFrame of risk/return metrics,
                "tickers":   list of ticker strings,
                "years":     int backtest window
            },
            ... (same structure for each bucket)
        }
    """
    bucket_data = {}

    for bucket_name, config in PORTFOLIO.items():
        prices     = fetch_prices(config["tickers"], config["years"])
        daily_ret  = compute_returns(prices)
        cum_ret    = compute_cumulative_returns(daily_ret)
        metrics    = compute_metrics(daily_ret)

        bucket_data[bucket_name] = {
            "prices":    prices,
            "daily_ret": daily_ret,
            "cum_ret":   cum_ret,
            "metrics":   metrics,
            "tickers":   config["tickers"],
            "years":     config["years"]
        }

        print(f"\n📊 {bucket_name} Metrics:")
        print(metrics.to_string())

    return bucket_data


# ── QUICK TEST ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data = load_all_buckets()
    print("\n✅ portfolio.py ran successfully — all buckets loaded.")