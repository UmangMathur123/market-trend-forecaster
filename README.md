# 📈 Gold, Silver & USD/INR Market Trend Analysis and Forecasting System

[![Live App](https://img.shields.io/badge/🚀%20Live%20Demo-Open%20App-059669?style=for-the-badge)](https://market-trend-forecaster-i3qd.onrender.com)

> **Live Hosted Dashboard:** **[https://market-trend-forecaster-i3qd.onrender.com](https://market-trend-forecaster-i3qd.onrender.com)** *(Hosted on Render with Docker + Redis)*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: 100% Passed](https://img.shields.io/badge/Tests-100%25%20Passed-brightgreen.svg)](#running-unit-tests)
[![Coverage: 89%](https://img.shields.io/badge/Coverage-89%25-brightgreen.svg)](#running-unit-tests)

An end-to-end quantitative financial analytics and machine learning dashboard designed to analyze historical trends, evaluate cross-asset correlations, train predictive models, and produce rule-based trading signals for **COMEX Gold Futures**, **COMEX Silver Futures**, and the **USD/INR Exchange Rate**.

---

## 🎯 Problem Statement
Precious metals (Gold and Silver) and foreign exchange rates (USD/INR) share complex macroeconomic dependencies. In India, retail gold and silver prices depend not only on international spot prices but heavily on currency depreciation against the US Dollar, import duties, and seasonal consumer demand. 

Retail investors, students, and analysts often face fragmented tools with:
1. High risk of **future data leakage** in machine learning forecasts.
2. Unreliable internet-dependent pipelines that crash during network outages.
3. Disconnect between international dollar-denominated prices ($/troy oz) and localized Indian retail units (₹/10g for gold, ₹/kg for silver).

This system provides a unified, leakage-free, dual-mode (online + offline fallback) quantitative workbench to track, analyze, model, and interpret these asset relationships.

---

## 🚀 Key Features
- **Dual-Mode Data Ingestion:** Live downloads via Yahoo Finance API (`yfinance`) with exponential backoff retry logic, backed by deterministic Geometric Brownian Motion (GBM) offline synthetic fallback.
- **Mathematical Technical Indicators:** Zero-dependency pandas/numpy implementations of 20/50 SMA, 20 EMA, Wilder's 14-day RSI, 12/26/9 MACD, Bollinger Bands, ATR, and 20-day annualized rolling volatility.
- **Cross-Asset Analytics:** Square Pearson correlation heatmap, 30-day rolling correlation trajectories, historical Gold/Silver ratio tracking with valuation thresholds (>80 undervalued silver, <50 undervalued gold), and auto-generated textual commentary.
- **Zero-Leakage ML Engineering:** 1/2/3/5/7-day lags, rolling mean/std shifted by $t-1$, price momentum, calendar seasonals, and strictly chronological 80/20 train/test splits.
- **Multi-Model Forecasting:** Linear Regression (fast baseline), Random Forest (recursive multi-step forecasting), ARIMA (AIC-driven $(p,d,q)$ grid search), and optional Meta Prophet.
- **Model Evaluation & Persistence:** Rigorous MAE, RMSE, MAPE, and Directional Accuracy (%) metrics with automated best-model selection. Models and metadata are persisted to disk with staleness auto-refresh.
- **Composite Signal Engine:** Normalized weighted scoring in $[-1.0, +1.0]$ synthesizing SMA crossovers, RSI extremes, MACD momentum, Bollinger band positioning, and model forecasts into **Bullish**, **Bearish**, or **Neutral** verdicts.
- **INR Physical Price Conversion:** Real-time conversion to Indian market pricing standards (₹/10g for gold, ₹/kg for silver) accounting for troy ounce metric conversions, complete with an interactive calculator and CSV exporter.

---

## 🏗️ System Architecture

```text
       ┌─────────────────────────────────────────────────────────┐
       │                DATA INGESTION & FALLBACK                │
       │   yfinance (Live API) ──[Network Fail?]──► GBM Sample   │
       └────────────────────────────┬────────────────────────────┘
                                    │ Clean OHLCV
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │                  CLEANER & ALIGNMENT                    │
       │   Deduplication ──► Fill Missing ──► IQR Outlier Clip   │
       │   Multi-Asset Inner-Join Trading Calendar Alignment     │
       └────────────────────────────┬────────────────────────────┘
                                    │ Aligned Data
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │                  INDICATOR COMPUTATION                  │
       │   SMA (20/50), EMA (20), Wilder RSI, MACD (12/26/9),    │
       │   Bollinger Bands (20, 2σ), Annual Volatility, ATR      │
       └────────────────────────────┬────────────────────────────┘
                                    │ Enriched Series
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │             FEATURE MATRIX & ZERO LEAKAGE               │
       │   Lags (1..7), Roll Mean/Std(t-1), Momentum(t-1)        │
       │   Chronological 80/20 Split (No Shuffling)              │
       └────────────────────────────┬────────────────────────────┘
                                    │ Train / Test Sets
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │               MODEL TRAINING & PERSISTENCE              │
       │   Linear Regression │ Random Forest │ ARIMA │ Prophet   │
       │   Auto-Save / Load via Joblib + JSON Metadata           │
       └────────────────────────────┬────────────────────────────┘
                                    │ Predictions & Forecasts
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │               EVALUATION & SIGNAL ENGINE                │
       │   Metrics: MAE, RMSE, MAPE, Directional Accuracy %      │
       │   Weighted Aggregator ──► Bullish / Bearish / Neutral   │
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │                   STREAMLIT DASHBOARD                   │
       │  Tab 1: Overview     │ Tab 2: Trends    │ Tab 3: Corr   │
       │  Tab 4: Forecast     │ Tab 5: Signal    │ Tab 6: INR    │
       └─────────────────────────────────────────────────────────┘
```

---

## 💻 Tech Stack

| Component | Library / Framework | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core language |
| **Web Dashboard** | Streamlit 1.32+ | Interactive UI & state management |
| **Data Manipulation** | Pandas 2.1+, NumPy 1.26+ | Time-series manipulation & numerical computing |
| **Data Sourcing** | yfinance 0.2.36+ | Historical financial market feeds |
| **Visualization** | Plotly 5.18+ | Candlestick charts, multi-row subplots, gauges |
| **Machine Learning** | Scikit-Learn 1.4+ | Linear Regression, Random Forest, metrics |
| **Time Series Stats** | Statsmodels 0.14+ | ARIMA $(p,d,q)$ state-space modeling & AIC grid |
| **Model Storage** | Joblib 1.3+ | Serialization of trained ML pipelines |
| **Testing & Quality** | Pytest 8.0+, Pytest-Cov | Unit test suite & code coverage measurement |
| **Optional ML** | Meta Prophet | Bayesian additive trend/seasonality decomposition |

---

## 📁 Repository Structure

```text
gold_silver_inr_forecast/
├── app.py                      # Main Streamlit dashboard (6 tabs)
├── config.py                   # Central constants, weights, and color theme
├── requirements.txt            # Production runtime dependencies
├── requirements-dev.txt        # Development and testing dependencies
├── requirements-optional.txt   # Optional packages (Prophet)
├── .gitignore                  # Git hygiene exclusions
│
├── analysis/                   # Quantitative analysis modules
│   ├── __init__.py
│   ├── correlation.py          # Heatmap, rolling correlation, Au/Ag ratio
│   └── indicators.py           # SMA, EMA, Wilder RSI, MACD, Bollinger, ATR
│
├── data/                       # Ingestion and cleaning
│   ├── __init__.py
│   ├── cleaner.py              # Outlier clipping, missing fill, date alignment
│   ├── loader.py               # yfinance downloader with fallback
│   └── sample/                 # Synthetic fallback datasets
│       ├── generate_sample.py  # GBM synthetic data generator
│       ├── gold_sample.csv
│       ├── silver_sample.csv
│       └── usd_inr_sample.csv
│
├── models/                     # Machine learning and forecasting
│   ├── __init__.py
│   ├── evaluate.py             # MAE, RMSE, MAPE, Directional Accuracy
│   ├── features.py             # Feature engineering with zero leakage
│   ├── forecast.py             # LR, Random Forest, ARIMA, Prophet
│   └── persistence.py          # Joblib save/load & metadata management
│
├── saved_models/               # Persisted models directory (.gitkeep)
│   └── .gitkeep
│
├── utils/                      # Helper utilities
│   ├── __init__.py
│   ├── helpers.py              # INR conversion, formatting, CSV exports
│   └── signals.py              # Rule-based Bullish/Bearish verdict engine
│
└── tests/                      # Automated test suite (Pytest)
    ├── __init__.py
    ├── conftest.py             # Deterministic synthetic test fixtures
    ├── test_data.py            # Cleaner and loader tests
    ├── test_indicators.py      # Indicator mathematical accuracy tests
    ├── test_features.py        # Leakage prevention and split tests
    ├── test_models.py          # Model fitting, evaluation, and ARIMA tests
    ├── test_persistence.py     # Joblib save/load roundtrip & staleness
    ├── test_signals.py         # Signal engine weighting and bound tests
    └── test_helpers.py         # Currency conversions and formatting tests
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.
- Git (optional).

### 1. Windows (PowerShell / CMD)
```powershell
# Navigate into the project folder
cd "d:\Market Trend Analysis\gold_silver_inr_forecast"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
# (or if using Command Prompt: .\.venv\Scripts\activate.bat)

# Install runtime and dev dependencies
pip install -r requirements-dev.txt
```

### 2. Linux / macOS (Bash / Zsh)
```bash
# Navigate into project folder
cd gold_silver_inr_forecast

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install runtime and dev dependencies
pip install -r requirements-dev.txt
```

---

## 🏃 Running the Application

Once dependencies are installed and `.venv` is activated:
```bash
streamlit run app.py
```
Your default browser will automatically open to `http://localhost:8501`.

---

## 🧪 Running Unit Tests

The test suite runs **100% offline** without any network requirement:
```bash
# Run all tests with coverage report
pytest tests --cov=data --cov=analysis --cov=models --cov=utils --cov-report=term-missing
```
**Current Test Status:**
- **62 tests passed** (100% green)
- **Code Coverage:** **89%** overall across all core library modules.

---

## 💾 Model Persistence & Staleness Management
- **Format:** Saved under `saved_models/{asset}_{model}_{YYYYMMDD}.joblib` with an accompanying JSON metadata file `{asset}_{model}_{YYYYMMDD}.json`.
- **Metadata Tracks:** Creation timestamp, training date boundaries, feature column names, evaluation metrics, and runtime library versions.
- **Auto-Retrain on Staleness:** By default, models older than **7 days** (`MODEL_MAX_AGE_DAYS` in `config.py`) are flagged as stale and automatically trigger retraining.
- **Fault-Tolerant:** Corrupted binaries or version mismatches are logged as warnings and automatically fall back to retraining without crashing the application.
- **UI Controls:** The sidebar provides a checkbox `"Use saved model if available"` and a `"🔄 Retrain and save models"` button to purge cached models on demand.

---

## 🌐 Offline Mode
When internet connectivity is unavailable, Yahoo Finance fails, or rate limits are encountered:
1. `data/loader.py` logs an informative notice.
2. The loader immediately switches to bundled offline CSVs (`data/sample/`).
3. If sample files do not exist, `generate_sample.py` dynamically synthesizes realistic OHLCV price histories using Geometric Brownian Motion (GBM).
4. The dashboard displays an offline data indicator badge.

---

## 🖼️ User Interface Tour (Screenshots)

| Tab | Feature Description | Preview |
| :--- | :--- | :--- |
| **1. Overview** | Live/Offline metric cards, 52-week High/Low, Volatility, Sparklines | `[ Overview Dashboard Placeholder ]` |
| **2. Trends** | Dark-mode Candlestick/Line charts, 20/50 SMA, 20 EMA, Bollinger Bands, RSI & MACD subplots | `[ Interactive Technical Chart Placeholder ]` |
| **3. Correlation**| Cross-asset Pearson heatmap, 30-day rolling correlation, Gold/Silver ratio with valuation bands | `[ Correlation Heatmap & Ratio Placeholder ]` |
| **4. Forecast** | Train/Test split chart, Multi-model evaluation table, Future forecast with 95% Confidence Intervals | `[ Forecast Model Comparison Placeholder ]` |
| **5. Signal** | Large colored badge verdict (Bullish/Bearish/Neutral), Score gauge, Rule-by-rule weight breakdown | `[ Trading Signal Engine Placeholder ]` |
| **6. INR View** | Converted Gold (₹/10g) & Silver (₹/kg), historical trends, interactive custom converter | `[ Physical INR Converter Placeholder ]` |

---

## 📊 Benchmark Model Performance (Sample Test Run)

| Asset | Model | MAE | RMSE | MAPE (%) | Directional Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Gold** | Linear Regression | 14.55 | 17.74 | 0.80% | 55.71% |
| **Gold** | Random Forest | 16.83 | 21.04 | 0.92% | 55.71% |
| **Gold** | ARIMA $(1, 1, 1)$ | 18.20 | 22.45 | 0.98% | 52.86% |
| **Silver**| Linear Regression | 0.32 | 0.41 | 1.35% | 54.20% |
| **Silver**| Random Forest | 0.36 | 0.46 | 1.51% | 51.40% |

*(Evaluated on a 20% holdout chronological test set without shuffling.)*

---

## ⚠️ Limitations
1. **Financial Market Stochasticity:** Market prices reflect complex macroeconomic shocks, geopolitical events, interest rate decisions, and sudden sentiment swings that statistical models cannot fully anticipate.
2. **Approximate INR Conversion:** Indian physical retail bullion prices include import duties (~12.5% on gold, ~7.5% on silver), 3% GST, refining charges, and local jeweler premiums. Calculated INR values represent landed COMEX spot equivalents and are typically 5–15% lower than retail jewelry store rates.
3. **Recursive Forecasting Accumulation:** While recursive multi-step forecasting enables multi-day horizon projections for tree-based models, estimation errors compound as the forecast horizon extends beyond 15–30 days.

---

## 🔮 Future Scope
- Integration with Indian domestic exchange data (MCX Gold/Silver futures feeds).
- Sentiment analysis pipeline mining RBI, US Federal Reserve statements, and financial headlines.
- Deep learning architectures (LSTM, Temporal Fusion Transformers).
- Automated portfolio rebalancing optimization based on mean-variance Markowitz frontiers.

---

## ⚖️ Disclaimer
> ⚠️ **Educational Use Only:** This application is developed strictly for educational and academic research purposes. It does not constitute financial, investment, or trading advice. Past performance is not indicative of future results. Always consult a certified financial advisor before committing capital to financial markets.

---

## ⏱️ 5-Minute Live Demo Script

Follow this script during practical evaluations, project demos, or viva presentations:

### Minute 0:00 – 1:00: Introduction & Overview (Tab 1)
- **Action:** Open the dashboard at `http://localhost:8501`. Point out the asset selector (Gold, Silver, USD/INR) and 1-Year quick range in the sidebar.
- **Talking Point:** *"We have developed an end-to-end market analysis and forecasting system for Gold, Silver, and USD/INR. Tab 1 displays the market overview cards showing the latest closing price, daily delta, 52-week high/low, annualized volatility, and 60-day price sparklines."*

### Minute 1:00 – 2:00: Trend Analysis & Indicators (Tab 2)
- **Action:** Click Tab 2 ("📈 Trends"). Toggle Candlestick view. Scroll down to show the synchronized subplots for 14-day RSI and 12/26/9 MACD.
- **Talking Point:** *"Tab 2 provides high-resolution technical charting. We implemented the mathematical formulas directly in NumPy and Pandas without external libraries. Notice how RSI oscillates between overbought (70) and oversold (30) levels, and the MACD histogram highlights shifts in momentum when crossing the zero baseline."*

### Minute 2:00 – 3:00: Correlation & Macro Dynamics (Tab 3)
- **Action:** Click Tab 3 ("🔗 Correlation"). Point out the correlation heatmap and the Gold/Silver ratio chart.
- **Talking Point:** *"In Tab 3, we analyze cross-asset dynamics. Gold and Silver exhibit strong positive correlation, while USD/INR impacts landed bullion import costs. The Gold/Silver ratio highlights relative valuation: a ratio above 80 historically indicates silver is undervalued relative to gold."*

### Minute 3:00 – 4:00: Forecasting & Model Comparison (Tab 4)
- **Action:** Click Tab 4 ("🤖 Forecast"). Select a 15-day horizon. Point to the model comparison table where the best model (lowest RMSE) is highlighted in green. Show the actual vs predicted test chart and future forecast with 95% confidence bands.
- **Talking Point:** *"In Tab 4, we perform time-series forecasting. Our feature matrix uses 1 to 7 day lags, rolling means, and momentum, strictly shifted to eliminate future data leakage. Data is split chronologically 80/20. We evaluate Linear Regression, Random Forest, and ARIMA, automatically selecting the champion model based on lowest test RMSE. Models are automatically serialized to disk with Joblib."*

### Minute 4:00 – 5:00: Signal Engine & INR View (Tabs 5 & 6)
- **Action:** Click Tab 5 ("🚦 Signal") to show the Bullish/Bearish verdict card and rule weightings. Then click Tab 6 ("💰 INR View") to show Gold ₹/10g and Silver ₹/kg conversions and test the quick calculator.
- **Talking Point:** *"Tab 5 synthesizes technical and machine learning signals into a single verdict between -1.0 and +1.0. Finally, Tab 6 converts international dollar spot prices into standard Indian retail units: gold in ₹ per 10 grams and silver in ₹ per kilogram using the real-time USD/INR rate."*

---

## 🎓 Viva Voce Cheat-Sheet (15 Key Q&As)

### 1. Why use a chronological split instead of random `train_test_split(shuffle=True)` or standard K-Fold?
Time-series data has strict temporal autocorrelation ($y_t$ depends on $y_{t-1}$). Shuffling data randomly causes lookahead bias—the model learns patterns from future dates to predict past dates. A chronological split (first 80% train, last 20% test) mimics real-world conditions where the model only learns from the past.

### 2. What is future data leakage and how is it prevented here?
Data leakage occurs when information from the target or test period leaks into training features. In this system:
- All rolling statistics (`Roll_Mean_5`, `Roll_Std_5`) and momentum metrics are computed on `Close.shift(1)`.
- Technical indicators (RSI, MACD) are shifted by 1 day before being supplied to model feature matrices.
- Row $t$ contains strictly data known at or before $t-1$.

### 3. How does ARIMA order $(p, d, q)$ selection work via AIC?
ARIMA models Auto-Regression ($p$), Differencing to achieve stationarity ($d$), and Moving Average errors ($q$). We perform a grid search over $p \in [0, 3], d \in [0, 1], q \in [0, 3]$ and evaluate Akaike's Information Criterion ($AIC = 2k - 2\ln(\hat{L})$). The order with the minimum AIC is selected because it balances model goodness-of-fit against overparameterization penalty ($2k$).

### 4. What is Wilder's smoothing in RSI and what do the 70/30 thresholds signify?
Wilder's RSI uses an exponential smoothing weight ($\alpha = 1/\text{period}$) rather than a simple moving average. RSI measures the magnitude of recent price gains relative to recent losses on a 0–100 scale:
$$\text{RS} = \frac{\text{Average Gain}}{\text{Average Loss}}, \quad \text{RSI} = 100 - \frac{100}{1 + \text{RS}}$$
RSI $\ge 70$ indicates an overbought market ripe for downward consolidation; RSI $\le 30$ indicates an oversold market ripe for a bounce.

### 5. How does MACD work and why is the histogram zero-crossover significant?
MACD is the difference between a 12-day fast EMA and a 26-day slow EMA. A 9-day EMA of the MACD serves as the Signal Line. The MACD Histogram is:
$$\text{MACD\_Hist} = \text{MACD Line} - \text{Signal Line}$$
When the histogram crosses above zero, fast momentum has exceeded slow momentum—a standard bullish crossover signal.

### 6. What is the difference between MAPE and RMSE, and why use both?
- **RMSE** ($\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$) penalizes large outlier errors heavily due to squaring. It has the same units as the asset price.
- **MAPE** ($\frac{100\%}{n}\sum |\frac{y_i - \hat{y}_i}{y_i}|$) is percentage-based and scale-independent.
We use RMSE to identify models that avoid catastrophic prediction misses, and MAPE to compare performance across assets with vastly different price magnitudes (e.g. Gold at \$2,000 vs Silver at \$25).

### 7. What is Directional Accuracy and why is it crucial for financial trading?
Directional Accuracy calculates the percentage of periods where the model correctly predicted the sign of price movement ($\text{sign}(\Delta y) == \text{sign}(\Delta \hat{y})$). In quantitative finance, a model can have a slightly higher dollar error (RMSE) but still be vastly more profitable if it correctly anticipates whether the market will finish higher or lower.

### 8. What does the Gold/Silver ratio indicate (>80 vs <50)?
The Gold/Silver ratio ($\frac{\text{Price of Gold/oz}}{\text{Price of Silver/oz}}$) represents how many ounces of silver are required to purchase one ounce of gold. Historically, the ratio oscillates between 50 and 70. When the ratio exceeds 80, silver is historically undervalued relative to gold. When it drops below 50, gold is undervalued relative to silver.

### 9. Why use recursive multi-step forecasting for Random Forest?
Standard scikit-learn regressors produce single-step-ahead predictions ($\hat{y}_{t+1}$). To forecast $H$ days into the future without retraining $H$ separate models, recursive forecasting predicts day $t+1$, appends that prediction as the latest observation, recalculates lagged features, and predicts day $t+2$, iterating until horizon $H$ is fulfilled.

### 10. How does the offline fallback mechanism work with Geometric Brownian Motion (GBM)?
If the Yahoo Finance API is unreachable, the system generates synthetic data using the stochastic differential equation:
$$S_t = S_0 \exp\left( \left(\mu - \frac{1}{2}\sigma^2\right)t + \sigma W_t \right)$$
where $\mu$ is annualized drift, $\sigma$ is annualized asset volatility, and $W_t$ is a Wiener process. This produces realistic price trajectories rather than crude random noise.

### 11. What is the macroeconomic relationship between USD/INR and Gold?
Gold is globally denominated in US Dollars. When the Indian Rupee depreciates against the Dollar (USD/INR rises), importing gold into India becomes more expensive in Rupee terms even if international COMEX dollar spot prices remain unchanged. Thus, USD/INR acts as a compounding multiplier on Indian domestic gold prices.

### 12. How does the composite Signal Engine weigh technical indicators?
The Signal Engine evaluates 5 separate rules: SMA Crossover (25%), RSI (20%), MACD (20%), Bollinger Bands (15%), and Forecast Direction (20%). Each rule returns a score from $-1.0$ (bearish) to $+1.0$ (bullish). The weighted average produces the final score: $\ge +0.25 \implies \text{Bullish}$, $\le -0.25 \implies \text{Bearish}$, else $\text{Neutral}$.

### 13. How are COMEX USD prices converted into Indian ₹/10g and ₹/kg?
- 1 troy ounce = 31.1035 grams.
- **Gold (₹ per 10 grams):**
  $$\text{Price}_{\text{INR/10g}} = \left(\frac{\text{Price}_{\text{USD/oz}}}{31.1035}\right) \times 10 \times \text{USD/INR}$$
- **Silver (₹ per 1 kilogram):**
  $$\text{Price}_{\text{INR/kg}} = \left(\frac{\text{Price}_{\text{USD/oz}}}{0.0311035}\right) \times \text{USD/INR}$$

### 14. Why is Joblib used for model persistence rather than raw Pickle?
`joblib.dump` and `joblib.load` are optimized specifically for Python objects containing large NumPy arrays and SciPy sparse matrices. Joblib bypasses Python object overhead and performs fast memory-mapped disk serialization. We accompany each model with a JSON metadata file to enforce a 7-day expiration (staleness) policy and log library version incompatibilities.

### 15. What are Bollinger Bands and what does price touching the outer bands signify?
Bollinger Bands consist of a 20-day SMA middle band with upper and lower bands positioned at $\pm 2$ rolling standard deviations:
$$\text{Upper} = \text{SMA}_{20} + 2\sigma, \quad \text{Lower} = \text{SMA}_{20} - 2\sigma$$
Under normal distribution assumptions, ~95% of price action occurs within the bands. Price penetrating the upper band indicates extreme short-term expansion (potentially overbought), while touching the lower band indicates extreme downward exhaustion (potentially oversold).
