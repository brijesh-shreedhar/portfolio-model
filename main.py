"""
main.py
-------
Entry point for the portfolio model. Runs the full pipeline:

  1. Fetch live market data for all buckets      (portfolio.py)
  2. Combine prices and build optimization inputs (optimize.py)
  3. Run Efficient Frontier optimization          (optimize.py)
  4. Print results and export to Excel            (optimize.py)
  5. Generate all six charts                      (visualize.py)

Usage:
    python main.py                        # Default $10,000 portfolio
    python main.py --value 25000          # Custom portfolio size
    python main.py --no-charts            # Skip chart generation
"""

import argparse
import time
import sys
import os

# ── Ensure local modules are importable regardless of working directory ────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from portfolio import load_all_buckets
from optimize  import (combine_prices, build_inputs,
                       build_constraints, run_optimization,
                       print_results, export_to_excel,
                       get_allocation)
from visualize import generate_all_charts


# ── BANNER ────────────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║           📊  PERSONAL PORTFOLIO MODEL  📊                   ║
║                                                              ║
║  Buckets : Blue Chip · AI/Semi · Growth · Value              ║
║  Method  : Modern Portfolio Theory — Efficient Frontier      ║
║  Data    : Yahoo Finance (live, auto-adjusted)               ║
║                                                              ║
║  ⚠️  For research purposes only. Not financial advice.        ║
╚══════════════════════════════════════════════════════════════╝
"""


# ── ARGUMENT PARSER ───────────────────────────────────────────────────────────
def parse_args():
    """
    Allows the script to accept optional command-line arguments.
    Examples:
        python main.py --value 50000
        python main.py --no-charts
    """
    parser = argparse.ArgumentParser(
        description="Run the portfolio optimization model."
    )
    parser.add_argument(
        "--value",
        type=float,
        default=10000,
        help="Total portfolio value in USD (default: 10000)"
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation (faster run for metrics only)"
    )
    return parser.parse_args()


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print(BANNER)
    start_time = time.time()

    # ── STEP 1: Load market data ───────────────────────────────────────────────
    print("━" * 65)
    print("  STEP 1 / 5 — Fetching live market data from Yahoo Finance")
    print("━" * 65)
    bucket_data = load_all_buckets()

    # ── STEP 2: Combine & build inputs ────────────────────────────────────────
    print("\n" + "━" * 65)
    print("  STEP 2 / 5 — Building optimization inputs")
    print("━" * 65)
    combined    = combine_prices(bucket_data)
    mu, sigma   = build_inputs(combined)
    bounds      = build_constraints(bucket_data)

    # ── STEP 3: Run Efficient Frontier optimization ────────────────────────────
    print("\n" + "━" * 65)
    print("  STEP 3 / 5 — Running Efficient Frontier optimization")
    print("━" * 65)
    results = run_optimization(mu, sigma, bounds)
    print_results(results)

    # ── STEP 4: Export to Excel ────────────────────────────────────────────────
    print("\n" + "━" * 65)
    print("  STEP 4 / 5 — Exporting results to Excel")
    print("━" * 65)
    export_to_excel(results, combined)

    # Discrete allocation for user's chosen portfolio size
    get_allocation(results, combined, portfolio_value=args.value)

    # ── STEP 5: Generate charts ────────────────────────────────────────────────
    if not args.no_charts:
        print("\n" + "━" * 65)
        print("  STEP 5 / 5 — Generating charts")
        print("━" * 65)
        generate_all_charts(bucket_data, results, mu, sigma)
    else:
        print("\n⏭️  Chart generation skipped (--no-charts flag set).")

    # ── SUMMARY ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print("\n" + "═" * 65)
    print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
    print(f"  📁 Charts saved to   : /charts")
    print(f"  📊 Excel saved to    : /data/optimization_results.xlsx")
    print(f"  💵 Portfolio size    : ${args.value:,.0f}")
    print("═" * 65)

    print("""
  Next steps:
  ─────────────────────────────────────────────────────────────
  1. Review the Max Sharpe allocation above
  2. Open data/optimization_results.xlsx for the full breakdown
  3. Open charts/ folder to view all visualizations
  4. Adjust portfolio_value above to match your actual budget
  5. Re-run anytime — data always pulls live from Yahoo Finance

  ⚠️  Remember: consult a licensed financial advisor before
      making any real investment decisions.
  ─────────────────────────────────────────────────────────────
    """)


# ── RUN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()