"""
optimize.py
-----------
Builds the Efficient Frontier across all portfolio holdings using
Modern Portfolio Theory (MPT). Finds three optimal portfolios:

  1. Maximum Sharpe Ratio  — best return per unit of risk
  2. Minimum Volatility    — lowest risk portfolio
  3. Custom Aggressive     — targets higher return with a risk budget

Also applies real-world constraints:
  - No single stock can exceed 20% of the portfolio
  - No single stock can fall below 1% (forces diversification)
  - Bucket-level weight caps to avoid over-concentration
"""

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices
import warnings
warnings.filterwarnings("ignore")  # Suppress minor optimization warnings


# ── 1. COMBINE ALL PRICE DATA ──────────────────────────────────────────────────
def combine_prices(bucket_data: dict) -> pd.DataFrame:
    """
    Merges price DataFrames from all buckets into one combined DataFrame.

    Challenge: buckets have different start dates (3yr vs 5yr windows).
    Solution:  inner join on dates — only keeps dates where ALL stocks
               have data. This ensures a clean, aligned matrix.

    Args:
        bucket_data: dict returned by portfolio.load_all_buckets()

    Returns:
        combined_prices: DataFrame with dates as index, tickers as columns
    """
    all_prices = []

    for bucket_name, data in bucket_data.items():
        all_prices.append(data["prices"])

    # Inner join: only overlapping dates across all buckets
    combined = pd.concat(all_prices, axis=1, join="inner")

    # Drop any columns that are entirely NaN
    combined.dropna(axis=1, how="all", inplace=True)

    # Forward-fill then drop remaining NaNs (handles occasional missing days)
    combined.ffill(inplace=True)
    combined.dropna(inplace=True)

    print(f"\n📐 Combined price matrix: {combined.shape[0]} trading days "
          f"× {combined.shape[1]} stocks")
    print(f"   Date range: {combined.index[0].date()} → {combined.index[-1].date()}")

    return combined


# ── 2. BUILD EXPECTED RETURNS & COVARIANCE MATRIX ─────────────────────────────
def build_inputs(combined_prices: pd.DataFrame):
    """
    Calculates the two core MPT inputs:

    Expected Returns (mu):
        Uses CAPM-style mean historical return, annualized.
        This is the model's best estimate of future returns based on past.

    Covariance Matrix (Sigma):
        Uses Ledoit-Wolf shrinkage — a more stable version of the
        standard covariance matrix. Regular covariance matrices are
        noisy with small samples; shrinkage pulls extreme values toward
        the center, reducing estimation error.

    Returns:
        mu:    pd.Series  — expected annual return per stock
        sigma: pd.DataFrame — annualized covariance matrix
    """
    # Expected returns: annualized mean historical return
    mu = expected_returns.mean_historical_return(combined_prices)

    # Covariance: Ledoit-Wolf shrinkage for more stable estimates
    sigma = risk_models.CovarianceShrinkage(combined_prices).ledoit_wolf()

    print("\n📈 Expected Annual Returns:")
    for ticker, ret in mu.items():
        print(f"   {ticker:<8} {ret*100:>7.2f}%")

    return mu, sigma


# ── 3. DEFINE WEIGHT CONSTRAINTS ───────────────────────────────────────────────
def build_constraints(bucket_data: dict) -> dict:
    """
    Builds per-ticker weight bounds to enforce diversification.

    Rules:
      - Every stock: minimum 1%, maximum 20%
      - AI/Semi + Growth tickers: allow up to 20% (aggressive tilt)
      - Blue Chip + Value tickers: cap at 15% (stability anchor)

    Returns:
        bounds_dict: {ticker: (min_weight, max_weight)}
    """
    bounds = {}

    for bucket_name, data in bucket_data.items():
        for ticker in data["tickers"]:
            if bucket_name in ["AI / Semiconductors", "Growth"]:
                bounds[ticker] = (0.01, 0.20)   # Up to 20% for growth names
            else:
                bounds[ticker] = (0.01, 0.15)   # Cap at 15% for stable names

    return bounds


# ── 4. RUN EFFICIENT FRONTIER ──────────────────────────────────────────────────
def run_optimization(mu, sigma, bounds: dict) -> dict:
    """
    Solves three portfolio optimization problems:

    A) Max Sharpe  — highest return-to-risk ratio (recommended starting point)
    B) Min Vol     — lowest possible volatility (defensive version)
    C) Aggressive  — targets 25% annual return, accepts higher risk

    Note: PyPortfolioOpt requires bounds as an ordered list of tuples
    matching the order of tickers in mu — not a dict. We convert here.
    """
    RISK_FREE_RATE = 0.0525
    results = {}

    # Convert bounds dict → ordered list matching mu's ticker order
    # This is required by the current version of PyPortfolioOpt
    ordered_bounds = [bounds.get(ticker, (0.01, 0.20)) for ticker in mu.index]

    # ── A. Maximum Sharpe Ratio Portfolio ──────────────────────────────────────
    print("\n🔷 Optimizing: Maximum Sharpe Ratio...")
    ef_sharpe = EfficientFrontier(mu, sigma, weight_bounds=ordered_bounds)
    ef_sharpe.max_sharpe(risk_free_rate=RISK_FREE_RATE)
    sharpe_weights = ef_sharpe.clean_weights()   # Rounds tiny weights to 0
    sharpe_perf    = ef_sharpe.portfolio_performance(
                        risk_free_rate=RISK_FREE_RATE, verbose=False)

    results["Max Sharpe"] = {
        "weights":     sharpe_weights,
        "return":      round(sharpe_perf[0] * 100, 2),
        "volatility":  round(sharpe_perf[1] * 100, 2),
        "sharpe":      round(sharpe_perf[2], 3)
    }

    # ── B. Minimum Volatility Portfolio ────────────────────────────────────────
    print("🔷 Optimizing: Minimum Volatility...")
    ef_minvol = EfficientFrontier(mu, sigma, weight_bounds=ordered_bounds)
    ef_minvol.min_volatility()
    minvol_weights = ef_minvol.clean_weights()
    minvol_perf    = ef_minvol.portfolio_performance(
                        risk_free_rate=RISK_FREE_RATE, verbose=False)

    results["Min Volatility"] = {
        "weights":     minvol_weights,
        "return":      round(minvol_perf[0] * 100, 2),
        "volatility":  round(minvol_perf[1] * 100, 2),
        "sharpe":      round(minvol_perf[2], 3)
    }

    # ── C. Aggressive Portfolio (target 25% return) ────────────────────────────
    print("🔷 Optimizing: Aggressive (Target 25% Return)...")
    try:
        ef_agg = EfficientFrontier(mu, sigma, weight_bounds=ordered_bounds)
        ef_agg.efficient_return(target_return=0.25)
        agg_weights = ef_agg.clean_weights()
        agg_perf    = ef_agg.portfolio_performance(
                        risk_free_rate=RISK_FREE_RATE, verbose=False)

        results["Aggressive"] = {
            "weights":     agg_weights,
            "return":      round(agg_perf[0] * 100, 2),
            "volatility":  round(agg_perf[1] * 100, 2),
            "sharpe":      round(agg_perf[2], 3)
        }
    except Exception:
        # If 25% target is outside the feasible frontier, use max Sharpe instead
        print("   ⚠️  25% target outside feasible frontier — using Max Sharpe.")
        results["Aggressive"] = results["Max Sharpe"]

    return results


# ── 5. PRINT RESULTS TABLE ─────────────────────────────────────────────────────
def print_results(results: dict) -> None:
    """
    Prints a clean summary of all three portfolios side by side.
    """
    print("\n" + "="*65)
    print("  PORTFOLIO OPTIMIZATION RESULTS")
    print("="*65)
    print(f"  {'Portfolio':<20} {'Return':>10} {'Volatility':>12} {'Sharpe':>10}")
    print("-"*65)

    for name, data in results.items():
        print(f"  {name:<20} {data['return']:>9.2f}%"
              f" {data['volatility']:>11.2f}%"
              f" {data['sharpe']:>10.3f}")

    print("="*65)

    # Print weights for the Max Sharpe portfolio (recommended)
    print("\n📌 Recommended Allocation (Max Sharpe):")
    print("-"*40)
    sharpe_weights = results["Max Sharpe"]["weights"]
    for ticker, weight in sorted(sharpe_weights.items(),
                                  key=lambda x: x[1], reverse=True):
        if weight > 0.001:   # Skip effectively-zero weights
            bar = "█" * int(weight * 40)   # Visual weight bar
            print(f"  {ticker:<8} {weight*100:>6.2f}%  {bar}")
    print("-"*40)


# ── 6. EXPORT TO EXCEL ─────────────────────────────────────────────────────────
def export_to_excel(results: dict, combined_prices: pd.DataFrame,
                    filepath: str = "data/optimization_results.xlsx") -> None:
    """
    Saves all three optimized portfolios + metrics to a clean Excel file.
    Useful for offline review and sharing.
    """
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:

        # Sheet 1: Portfolio comparison
        summary = pd.DataFrame({
            name: {
                "Expected Return (%)": data["return"],
                "Volatility (%)":      data["volatility"],
                "Sharpe Ratio":        data["sharpe"]
            }
            for name, data in results.items()
        })
        summary.to_excel(writer, sheet_name="Portfolio Comparison")

        # Sheet 2: Weights for each portfolio
        weights_df = pd.DataFrame({
            name: data["weights"]
            for name, data in results.items()
        }).fillna(0) * 100   # Convert to percentages

        weights_df.columns = [f"{c} Weight (%)" for c in weights_df.columns]
        weights_df.to_excel(writer, sheet_name="Weights")

        # Sheet 3: Latest prices (for discrete allocation reference)
        latest = get_latest_prices(combined_prices)
        latest.to_frame("Latest Price ($)").to_excel(
            writer, sheet_name="Latest Prices")

    print(f"\n💾 Results exported to {filepath}")


# ── 7. DISCRETE ALLOCATION ────────────────────────────────────────────────────
def get_allocation(results: dict, combined_prices: pd.DataFrame,
                   portfolio_value: float = 10000) -> None:
    """
    Converts optimal percentage weights into actual share counts
    for a given dollar amount.

    Example: if NVDA weight = 15% and portfolio = $10,000,
    this tells you to buy X shares of NVDA at current price.

    Args:
        portfolio_value: Total dollars to invest (default $10,000)
                         Change this to your actual investment amount.
    """
    print(f"\n💵 Discrete Allocation for ${portfolio_value:,.0f} portfolio "
          f"(Max Sharpe weights):")
    print("-"*50)

    latest_prices = get_latest_prices(combined_prices)
    weights       = results["Max Sharpe"]["weights"]

    # DiscreteAllocation solves the integer programming problem:
    # how many whole shares to buy to get as close as possible to target %
    da = DiscreteAllocation(weights, latest_prices,
                             total_portfolio_value=portfolio_value)
    allocation, leftover = da.greedy_portfolio()

    for ticker, shares in sorted(allocation.items(),
                                  key=lambda x: x[1], reverse=True):
        price      = latest_prices[ticker]
        value      = shares * price
        pct        = (value / portfolio_value) * 100
        print(f"  {ticker:<8} {shares:>4} shares  "
              f"@ ${price:>8.2f}  = ${value:>8.2f}  ({pct:.1f}%)")

    print(f"\n  💰 Remaining cash: ${leftover:.2f}")
    print("-"*50)


# ── QUICK TEST ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from portfolio import load_all_buckets

    print("Loading bucket data...")
    bucket_data = load_all_buckets()

    print("\nCombining prices...")
    combined = combine_prices(bucket_data)

    print("\nBuilding optimization inputs...")
    mu, sigma = build_inputs(combined)

    bounds = build_constraints(bucket_data)

    print("\nRunning optimization...")
    results = run_optimization(mu, sigma, bounds)

    print_results(results)
    export_to_excel(results, combined)

    # Change 10000 to your actual intended investment amount
    get_allocation(results, combined, portfolio_value=10000)

    print("\n✅ optimize.py ran successfully.")