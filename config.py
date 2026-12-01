"""
config.py
=========
Central configuration for the Gold, Silver & USD/INR Forecast System.
Every tunable constant lives here so the rest of the codebase stays clean.
"""

# ──────────────────────────────────────────────
# 1. TICKER SYMBOLS  (Yahoo Finance format)
# ──────────────────────────────────────────────
TICKERS: dict[str, str] = {
    "Gold": "GC=F",        # COMEX Gold Futures (USD / troy oz)
    "Silver": "SI=F",      # COMEX Silver Futures (USD / troy oz)
    "USD/INR": "INR=X",    # USD to INR exchange rate
}

# Human-friendly labels
ASSET_LABELS: dict[str, str] = {
    "Gold": "Gold (COMEX)",
    "Silver": "Silver (COMEX)",
    "USD/INR": "USD / INR",
}

# ──────────────────────────────────────────────
# 2. DATE RANGE PRESETS  (sidebar quick picks)
# ──────────────────────────────────────────────
DATE_RANGE_OPTIONS: dict[str, int] = {
    "1 Month": 30,
    "3 Months": 90,
    "6 Months": 180,
    "1 Year": 365,
    "2 Years": 730,
    "5 Years": 1825,
}

# Default date range (days back from today)
DEFAULT_LOOKBACK_DAYS: int = 365

# Maximum years of data to fetch (yfinance limit guard)
MAX_HISTORY_YEARS: int = 10

# ──────────────────────────────────────────────
# 3. TECHNICAL INDICATOR WINDOWS
# ──────────────────────────────────────────────
SMA_SHORT: int = 20          # Short Simple Moving Average
SMA_LONG: int = 50           # Long Simple Moving Average
EMA_SPAN: int = 20           # Exponential Moving Average span

RSI_PERIOD: int = 14         # Relative Strength Index look-back
RSI_OVERBOUGHT: int = 70     # RSI overbought threshold
RSI_OVERSOLD: int = 30       # RSI oversold threshold

MACD_FAST: int = 12          # MACD fast EMA
MACD_SLOW: int = 26          # MACD slow EMA
MACD_SIGNAL: int = 9         # MACD signal line

BOLLINGER_WINDOW: int = 20   # Bollinger Band window
BOLLINGER_STD: int = 2       # Bollinger Band std-dev multiplier

ROLLING_CORR_WINDOW: int = 30  # Rolling correlation window (days)

# ──────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ──────────────────────────────────────────────
LAG_DAYS: list[int] = [1, 2, 3, 5, 7]        # Lag features
ROLLING_WINDOWS: list[int] = [5, 10, 20]      # Rolling mean / std windows
RANDOM_STATE: int = 42                         # Reproducibility seed

# ──────────────────────────────────────────────
# 5. MODEL / TRAIN-TEST CONFIGURATION
# ──────────────────────────────────────────────
TEST_SPLIT_RATIO: float = 0.20   # Last 20 % of data for testing (time-based)

# Forecast horizons available in the sidebar
FORECAST_HORIZONS: list[int] = [7, 15, 30]
DEFAULT_HORIZON: int = 15

# ARIMA grid-search bounds  (p, d, q)
ARIMA_P_RANGE: range = range(0, 4)
ARIMA_D_RANGE: range = range(0, 2)
ARIMA_Q_RANGE: range = range(0, 4)

# Random Forest hyper-parameters
RF_N_ESTIMATORS: int = 200
RF_MAX_DEPTH: int = 10

# ──────────────────────────────────────────────
# 6. UI / THEME COLOURS  (dark-mode friendly)
# ──────────────────────────────────────────────
COLOR_GOLD: str = "#FFD700"
COLOR_SILVER: str = "#C0C0C0"
COLOR_USD_INR: str = "#1E90FF"
COLOR_BULLISH: str = "#00C853"
COLOR_BEARISH: str = "#FF1744"
COLOR_NEUTRAL: str = "#FFC107"
COLOR_BG_CARD: str = "#1E1E2F"
COLOR_TEXT: str = "#FAFAFA"

ASSET_COLORS: dict[str, str] = {
    "Gold": COLOR_GOLD,
    "Silver": COLOR_SILVER,
    "USD/INR": COLOR_USD_INR,
}

# ──────────────────────────────────────────────
# 7. SIGNAL ENGINE WEIGHTS
# ──────────────────────────────────────────────
SIGNAL_WEIGHTS: dict[str, float] = {
    "sma_crossover": 0.25,
    "rsi":           0.20,
    "macd":          0.20,
    "bollinger":     0.15,
    "forecast_dir":  0.20,
}

# Thresholds for the final score  (-1 to +1 scale)
BULLISH_THRESHOLD: float = 0.25
BEARISH_THRESHOLD: float = -0.25

# ──────────────────────────────────────────────
# 8. CONVERSION CONSTANTS
# ──────────────────────────────────────────────
TROY_OZ_PER_GRAM: float = 0.03215      # 1 gram ≈ 0.03215 troy ounces
GRAMS_PER_TROY_OZ: float = 31.1035     # 1 troy ounce = 31.1035 grams
KG_PER_TROY_OZ: float = 0.0311035      # 1 troy ounce in kilograms

# Indian gold price convention: price per 10 grams
GOLD_GRAMS_UNIT: int = 10
# Indian silver price convention: price per 1 kilogram
SILVER_KG_UNIT: int = 1

# ──────────────────────────────────────────────
# 9. DATA PATHS
# ──────────────────────────────────────────────
import pathlib

PROJECT_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent
DATA_DIR: pathlib.Path = PROJECT_ROOT / "data"
SAMPLE_DATA_DIR: pathlib.Path = DATA_DIR / "sample"
MODELS_DIR: pathlib.Path = PROJECT_ROOT / "saved_models"

# ──────────────────────────────────────────────
# 10. MISC
# ──────────────────────────────────────────────
CACHE_TTL_SECONDS: int = 3600          # 1-hour Streamlit cache TTL
YFINANCE_RETRIES: int = 3             # Retry count for yfinance downloads
MODEL_MAX_AGE_DAYS: int = 7           # Stale saved models older than 7 days auto-retrain
LOG_LEVEL: str = "INFO"               # Application log level
DISCLAIMER: str = (
    "⚠️ **Disclaimer**: This application is for **educational purposes only**. "
    "It does not constitute investment advice. Market prices are influenced by "
    "countless factors that no model can fully capture. Always consult a qualified "
    "financial advisor before making investment decisions."
)
