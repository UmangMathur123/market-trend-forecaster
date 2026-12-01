"""
data/sample/generate_sample.py
==============================
Generates realistic synthetic market data for Gold, Silver and USD/INR.
Used as a fallback when yfinance is unavailable (no internet, API down, etc.).

The data is intentionally *not* random noise — it uses a geometric Brownian
motion (GBM) model so that charts look realistic in a demo.
"""

import pathlib
import numpy as np
import pandas as pd

# ---------------------  Configuration  ---------------------

# Starting prices (approximate real-world levels)
SEED_PRICES: dict[str, float] = {
    "Gold": 1950.0,      # USD per troy ounce
    "Silver": 24.0,      # USD per troy ounce
    "USD_INR": 83.0,     # INR per 1 USD
}

# Annualised parameters (mu = drift, sigma = volatility)
GBM_PARAMS: dict[str, dict[str, float]] = {
    "Gold":    {"mu": 0.06, "sigma": 0.15},
    "Silver":  {"mu": 0.04, "sigma": 0.25},
    "USD_INR": {"mu": 0.02, "sigma": 0.06},
}

NUM_TRADING_DAYS: int = 252 * 5   # ~5 years of weekday data
RANDOM_SEED: int = 42


def _generate_ohlcv(
    name: str,
    start_price: float,
    mu: float,
    sigma: float,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Simulate daily OHLCV data via geometric Brownian motion.

    Parameters
    ----------
    name : str
        Asset name (used only in logging).
    start_price : float
        Price on day 0.
    mu : float
        Annualised expected return (drift).
    sigma : float
        Annualised volatility.
    n_days : int
        Number of trading days to simulate.
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: Date, Open, High, Low, Close, Volume
    """
    dt = 1 / 252  # one trading day expressed in years
    # Daily log-returns from GBM
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_days)
    # Cumulative price path
    close_prices = start_price * np.exp(np.cumsum(log_returns))

    # Build OHLCV
    # Open  = previous close (shifted by 1)
    open_prices = np.roll(close_prices, 1)
    open_prices[0] = start_price

    # High / Low = close ± random intraday range (0.2 %–1.5 %)
    intraday_range = rng.uniform(0.002, 0.015, size=n_days)
    high_prices = np.maximum(open_prices, close_prices) * (1 + intraday_range)
    low_prices = np.minimum(open_prices, close_prices) * (1 - intraday_range)

    # Volume = random between 50 k–500 k (not meaningful for futures, but realistic-looking)
    volume = rng.integers(50_000, 500_000, size=n_days)

    # Date index: business days starting 5 years ago from a fixed anchor
    end_date = pd.Timestamp("2026-11-18")
    dates = pd.bdate_range(end=end_date, periods=n_days)

    df = pd.DataFrame({
        "Date": dates,
        "Open": np.round(open_prices, 2),
        "High": np.round(high_prices, 2),
        "Low": np.round(low_prices, 2),
        "Close": np.round(close_prices, 2),
        "Volume": volume,
    })

    return df


def generate_all_samples(output_dir: pathlib.Path | None = None) -> dict[str, pd.DataFrame]:
    """
    Generate and save sample CSVs for every asset.

    Parameters
    ----------
    output_dir : pathlib.Path, optional
        Where to save the CSVs.  Defaults to this file's directory.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of asset key -> DataFrame.
    """
    if output_dir is None:
        output_dir = pathlib.Path(__file__).resolve().parent

    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)
    result: dict[str, pd.DataFrame] = {}

    for name, start_price in SEED_PRICES.items():
        params = GBM_PARAMS[name]
        df = _generate_ohlcv(
            name=name,
            start_price=start_price,
            mu=params["mu"],
            sigma=params["sigma"],
            n_days=NUM_TRADING_DAYS,
            rng=rng,
        )
        filename = f"{name.lower()}_sample.csv"
        filepath = output_dir / filename
        df.to_csv(filepath, index=False)
        result[name] = df
        print(f"  ✓ Saved {filepath}  ({len(df)} rows)")

    return result


# Allow running directly:  python -m data.sample.generate_sample
if __name__ == "__main__":
    print("Generating sample data …")
    generate_all_samples()
    print("Done.")
