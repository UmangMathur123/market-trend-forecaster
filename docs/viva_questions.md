# Comprehensive Viva Voce Preparation Guide
## Gold, Silver and USD/INR Market Trend Analysis and Forecasting System

This guide prepares students to defend the project in an academic oral examination (viva voce). Each entry includes a **direct answer** suitable for the examiner, followed by a **technical deep dive** and **practical tips**.

---

### Table of Contents
1. [Why a chronological split instead of random train_test_split(shuffle=True)?](#q1-why-a-chronological-split-instead-of-random-train_test_splitshuffletrue)
2. [What is future data leakage and how does your architecture prevent it?](#q2-what-is-future-data-leakage-and-how-does-your-architecture-prevent-it)
3. [Why use ARIMA and what do the parameters (p, d, q) represent?](#q3-why-use-arima-and-what-do-the-parameters-p-d-q-represent)
4. [How does AIC grid search automatically select the best ARIMA order?](#q4-how-does-aic-grid-search-automatically-select-the-best-arima-order)
5. [What is the difference between RMSE and MAPE, and why report both?](#q5-what-is-the-difference-between-rmse-and-mape-and-why-report-both)
6. [What is Directional Accuracy and why is it often more important than RMSE?](#q6-what-is-directional-accuracy-and-why-is-it-often-more-important-than-rmse)
7. [What is overfitting, and how do you prevent it in Random Forest?](#q7-what-is-overfitting-and-how-do-you-prevent-it-in-random-forest)
8. [Why are financial markets inherently difficult to predict? (EMH vs. Reality)](#q8-why-are-financial-markets-inherently-difficult-to-predict-emh-vs-reality)
9. [What is the difference between correlation and causation in market analysis?](#q9-what-is-the-difference-between-correlation-and-causation-in-market-analysis)
10. [What does the Gold/Silver ratio signify and what do the >80 and <50 thresholds mean?](#q10-what-does-the-goldsilver-ratio-signify-and-what-do-the-80-and-50-thresholds-mean)
11. [What is Wilder's smoothing in RSI and what do the 70 and 30 levels indicate?](#q11-what-is-wilders-smoothing-in-rsi-and-what-do-the-70-and-30-levels-indicate)
12. [How is MACD computed and what is the significance of the histogram crossing zero?](#q12-how-is-macd-computed-and-what-is-the-significance-of-the-histogram-crossing-zero)
13. [What are Bollinger Bands and what does price piercing the outer bands imply?](#q13-what-are-bollinger-bands-and-what-does-price-piercing-the-outer-bands-imply)
14. [How does recursive multi-step forecasting work for ML models like Random Forest?](#q14-how-does-recursive-multi-step-forecasting-work-for-ml-models-like-random-forest)
15. [How does your offline fallback mechanism work using Geometric Brownian Motion?](#q15-how-does-your-offline-fallback-mechanism-work-using-geometric-brownian-motion)
16. [What is the macroeconomic relationship between USD/INR and domestic Gold prices?](#q16-what-is-the-macroeconomic-relationship-between-usdinr-and-domestic-gold-prices)
17. [How does your composite Signal Engine aggregate individual rules into a verdict?](#q17-how-does-your-composite-signal-engine-aggregate-individual-rules-into-a-verdict)
18. [How are COMEX USD prices converted into Indian ₹/10g and ₹/kg benchmarks?](#q18-how-are-comex-usd-prices-converted-into-indian-10g-and-kg-benchmarks)
19. [Why use Joblib instead of raw Python Pickle for model persistence?](#q19-why-use-joblib-instead-of-raw-python-pickle-for-model-persistence)
20. [What are the main limitations of this system and how would you extend it in industry?](#q20-what-are-the-main-limitations-of-this-system-and-how-would-you-extend-it-in-industry)

---

### Q1: Why a chronological split instead of random `train_test_split(shuffle=True)`?

**Direct Answer for Examiner:**  
"Financial market data has a strict temporal order. If we randomly shuffle the data before splitting, we train the model on future observations and test it on past ones. This introduces look-ahead bias and inflates test performance. To mirror real-world deployment, we train strictly on the first 80% of historical dates and test on the final 20% chronologically."

**Technical Deep-Dive:**  
* In cross-sectional data (e.g., house prices or patient records), observations are assumed to be independent and identically distributed (i.i.d.).
* In time-series data, consecutive observations are autocorrelated: $P_t$ depends strongly on $P_{t-1}$.
* If day $t$ is placed in the test set while days $t-1$ and $t+1$ are in the training set, the model essentially interpolates between known adjacent days rather than predicting the unseen future.
* In our code (`models/features.py`), `time_based_split()` partitions the index chronologically:
  $$\text{Train Dates} \le T_{\text{split}} < \text{Test Dates}$$
  guaranteeing that $\max(\text{Train Dates}) < \min(\text{Test Dates})$.

---

### Q2: What is future data leakage and how does your architecture prevent it?

**Direct Answer for Examiner:**  
"Data leakage occurs when information from the target or from the future is inadvertently included in the feature set at time $t$. In our architecture, every single feature at time $t$—including autoregressive price lags, rolling means, and technical indicators—is shifted by at least one day ($t-1$ or earlier). The target column `Close` at time $t$ is strictly excluded from the feature matrix $X$."

**Technical Deep-Dive:**  
Common student leakage pitfalls and our solutions:
1. **Unshifted Rolling Statistics**: If `Roll_Mean_5` at day $t$ averages days $t-4$ through $t$, it contains today's closing price. We solve this by computing the rolling window on `df['Close'].shift(1)`:
   $$\text{Roll\_Mean}_{5, t} = \frac{1}{5}\sum_{i=1}^{5} P_{t-i}$$
2. **Global Normalization Leakage**: Calculating global Min-Max scaling or Z-score parameters across the entire dataset exposes test distributions to the training phase. We fit models on unscaled or strictly train-fitted transformations.
3. **Target Ingestion**: In `build_feature_matrix()`, the target column `Close` is separated into vector $y$, and the OHLCV columns are explicitly dropped from $X$.

---

### Q3: Why use ARIMA and what do the parameters $(p, d, q)$ represent?

**Direct Answer for Examiner:**  
"ARIMA stands for Auto-Regressive Integrated Moving Average. It is a benchmark statistical model designed for non-stationary time series with trends. 
* **$p$ (Auto-Regressive order)**: The number of lagged past observations used to predict the current value.
* **$d$ (Integrated/Differencing order)**: The number of times the series must be differenced ($\Delta P_t = P_t - P_{t-1}$) to make it stationary.
* **$q$ (Moving Average order)**: The number of lagged forecast error terms included in the model."

**Technical Deep-Dive:**  
* The general equation for $\text{ARIMA}(p, d, q)$ using the backshift operator $B$ is:
  $$\left(1 - \sum_{i=1}^p \phi_i B^i\right) (1 - B)^d P_t = c + \left(1 + \sum_{j=1}^q \theta_j B^j\right) \epsilon_t$$
* Raw asset prices are typically non-stationary (unit root processes with $d=1$). Differencing once yields daily returns:
  $$\Delta P_t = P_t - P_{t-1}$$
  which typically exhibit a constant mean around zero, satisfying the weak stationarity requirement for estimating $\phi$ and $\theta$.

---

### Q4: How does AIC grid search automatically select the best ARIMA order?

**Direct Answer for Examiner:**  
"Instead of guessing $(p, d, q)$ or manually interpreting ACF and PACF plots, our system performs an automated grid search across candidate orders ($p \in [0..3], d \in [0..1], q \in [0..3]$) and selects the combination that minimizes the Akaike Information Criterion (AIC). AIC balances goodness-of-fit against model complexity to prevent overfitting."

**Technical Deep-Dive:**  
* Mathematical definition of AIC:
  $$\text{AIC} = 2k - 2\ln(\hat{L})$$
  where $k = p + q + 1$ is the total count of estimated parameters and $\hat{L}$ is the maximized likelihood of the fitted model.
* Adding more AR or MA terms will always increase the likelihood $\hat{L}$ (improving in-sample fit), but the $2k$ term penalizes complexity.
* The parameter set that produces the lowest AIC represents the most parsimonious model with the highest out-of-sample predictive power.

---

### Q5: What is the difference between RMSE and MAPE, and why report both?

**Direct Answer for Examiner:**  
"RMSE (Root Mean Squared Error) measures error in original price units (e.g., dollars), penalizing large outliers heavily due to the squaring operation. MAPE (Mean Absolute Percentage Error) is a scale-independent percentage. We need both because RMSE shows absolute magnitude on a specific asset, whereas MAPE allows direct apples-to-apples performance comparisons across assets with very different price levels, such as Gold (\$2,000/oz) versus Silver (\$25/oz)."

**Technical Deep-Dive:**  
$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$$
$$\text{MAPE} = \frac{100\%}{N}\sum_{i=1}^N \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$
* An RMSE of $\$15$ is outstanding for Gold (\$2,000 price base $\rightarrow 0.75\%$ error), but catastrophic for Silver (\$25 price base $\rightarrow 60\%$ error).
* By reporting MAPE alongside RMSE, examiners can immediately confirm that the models perform consistently across different price scales.

---

### Q6: What is Directional Accuracy and why is it often more important than RMSE?

**Direct Answer for Examiner:**  
"Directional Accuracy measures the percentage of days the model correctly predicts whether tomorrow's price will move UP or DOWN relative to today. In quantitative trading, directional correctness often matters more than minimizing price point errors. A model could have a very low RMSE by constantly outputting yesterday's price, yet have zero directional predictive power and lose money in actual trading."

**Technical Deep-Dive:**  
$$\text{Directional Accuracy} = \frac{100\%}{N-1}\sum_{i=2}^N \mathbb{I}\left(\text{sgn}(y_i - y_{i-1}) == \text{sgn}(\hat{y}_i - y_{i-1})\right)$$
* If an asset rises from \$100 to \$110, a prediction of \$102 is directionally correct (profitable long trade), despite an absolute error of \$8.
* A prediction of \$99 has a smaller absolute error (\$1), but is directionally wrong and produces a trading loss.
* Academic benchmark: Random coin-tossing yields $\approx 50\%$. Models achieving $>54\text{--}56\%$ out-of-sample directional accuracy provide statistically significant edge in financial time series.

---

### Q7: What is overfitting, and how do you prevent it in Random Forest?

**Direct Answer for Examiner:**  
"Overfitting occurs when a machine learning model memorizes idiosyncratic noise and random fluctuations in the training set rather than learning generalizable market patterns, resulting in low training error but high out-of-sample test error. In our Random Forest implementation, we prevent overfitting by limiting the maximum tree depth (`max_depth=10`), building an ensemble of $B=200$ decorrelated trees, and using random feature sub-sampling at every split."

**Technical Deep-Dive:**  
* A single, unconstrained decision tree can grow until every training observation occupies its own leaf node ($\text{Train MSE} = 0$), resulting in high variance.
* Random Forests mitigate this via **bootstrap aggregation (bagging)**: each of the $B$ trees is trained on a distinct bootstrap sample of the training data.
* Furthermore, at each internal node split, only a random subset of features (typically $\sqrt{M}$) is considered. This decorrelates individual trees so that averaging their predictions reduces overall variance:
  $$\text{Var}(\bar{T}) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$$
  where lower inter-tree correlation $\rho$ directly suppresses ensemble variance.

---

### Q8: Why are financial markets inherently difficult to predict? (EMH vs. Reality)

**Direct Answer for Examiner:**  
"Financial markets are hard to predict because they exhibit a low signal-to-noise ratio, non-stationarity, and reflexive human behavior. Under the Efficient Market Hypothesis (EMH), new public information is rapidly priced in by millions of competing participants, causing price changes to resemble a random walk. However, behavioral biases, liquidity imbalances, and macroeconomic cycles create localized momentum and mean-reverting tendencies that quantitative models can systematically evaluate."

**Technical Deep-Dive:**  
* Price change dynamics can be represented as:
  $$P_t = P_{t-1} + \mu + \epsilon_t$$
  where $\epsilon_t$ contains unpredictability driven by breaking news (geopolitical events, surprise rate hikes, earnings surprises).
* Financial time series also suffer from regime shifts: a statistical relationship observed during low-interest-rate quantitative easing can invert during inflationary periods.
* Our system addresses this by incorporating rolling window indicators and multi-model benchmarking rather than relying on a single static model.

---

### Q9: What is the difference between correlation and causation in market analysis?

**Direct Answer for Examiner:**  
"Correlation measures the degree to which two asset series move together statistically, expressed via the Pearson coefficient $r \in [-1, 1]$. Causation implies that price movement in one asset directly forces a movement in the other. For example, Gold and Silver have a high positive correlation ($r \approx 0.80$) because both react similarly to inflation and monetary policy, but a rise in Gold does not physically cause Silver to rise. Conflating correlation with causation can lead to spurious trading signals."

**Technical Deep-Dive:**  
* Pearson correlation:
  $$r_{X, Y} = \frac{\sum (X_i - \bar{X})(Y_i - \bar{Y})}{\sqrt{\sum (X_i - \bar{X})^2 \sum (Y_i - \bar{Y})^2}}$$
* Shared Latent Drivers: Both Gold and Silver prices respond to the US Dollar Index (DXY) and real Treasury yields. When real interest rates drop, non-yielding precious metals become more attractive, driving both upward simultaneously.
* In our application, the correlation tab visualizes rolling 30-day correlations, demonstrating that cross-asset relationships are dynamic rather than fixed constants.

---

### Q10: What does the Gold/Silver ratio signify and what do the >80 and <50 thresholds mean?

**Direct Answer for Examiner:**  
"The Gold/Silver ratio is calculated by dividing the price of Gold per ounce by the price of Silver per ounce. It shows how many ounces of silver are required to purchase one ounce of gold. Historically, its modern long-term average is roughly 65:1. 
* **Ratio $> 80$**: Silver is historically undervalued relative to gold (or gold is expensive), often presenting an attractive mean-reversion buying opportunity for silver.
* **Ratio $< 50$**: Gold is undervalued relative to silver, indicating extended silver outperformance typically seen during strong industrial manufacturing cycles."

**Technical Deep-Dive:**  
$$\text{Gold/Silver Ratio}_t = \frac{\text{Price}_{\text{Gold}, t}}{\text{Price}_{\text{Silver}, t}}$$
* The earth's crustal abundance ratio of silver to gold is roughly 19:1, but modern mining extraction ratios sit near 8:1.
* In financial markets, silver has smaller market liquidity and higher industrial beta (electronics, solar photovoltaics). During economic distress, investors seek gold first (driving the ratio $>80$). During economic recoveries, industrial silver demand surges, compressing the ratio towards 50.

---

### Q11: What is Wilder's smoothing in RSI and what do the 70 and 30 levels indicate?

**Direct Answer for Examiner:**  
"The Relative Strength Index (RSI) is a momentum oscillator bounded between 0 and 100. J. Welles Wilder's smoothing method uses a modified exponential moving average with $\alpha = 1/N$ (where $N=14$) to smooth average price gains and losses. 
* **RSI $\ge 70$**: The asset is considered **overbought**, indicating aggressive buying that may be vulnerable to a downward price correction.
* **RSI $\le 30$**: The asset is considered **oversold**, indicating extended selling pressure that may precede an upward rebound."

**Technical Deep-Dive:**  
$$\text{RS} = \frac{\text{Smoothed Average Gain}_{14}}{\text{Smoothed Average Loss}_{14}}$$
$$\text{RSI} = 100 - \left(\frac{100}{1 + \text{RS}}\right)$$
* In standard SMA smoothing, the oldest day drops out abruptly, causing artificial jumps in the indicator value. Wilder's exponential smoothing assigns decaying weights to all past days, ensuring smooth continuity:
  $$\text{AvgGain}_t = \frac{\text{AvgGain}_{t-1} \times 13 + \text{Gain}_t}{14}$$

---

### Q12: How is MACD computed and what is the significance of the histogram crossing zero?

**Direct Answer for Examiner:**  
"MACD (Moving Average Convergence Divergence) evaluates trend momentum. It consists of:
1. **MACD Line**: $\text{EMA}_{12} - \text{EMA}_{26}$
2. **Signal Line**: 9-day EMA of the MACD Line
3. **MACD Histogram**: $\text{MACD Line} - \text{Signal Line}$
When the histogram crosses above zero, the fast 12-day EMA has crossed above the 9-day signal baseline, confirming accelerating upward bullish momentum."

**Technical Deep-Dive:**  
* The MACD line measures the absolute spread between short-term and medium-term moving averages.
* When price trends strongly upward, the 12-day EMA rises faster than the 26-day EMA, expanding the MACD line.
* The Signal Line acts as a trailing smoothing filter.
* A zero-line histogram crossover indicates a directional shift in momentum:
  $$\text{Hist}_t > 0 \iff \text{MACD}_t > \text{Signal}_t \quad (\text{Bullish Phase})$$
  $$\text{Hist}_t < 0 \iff \text{MACD}_t < \text{Signal}_t \quad (\text{Bearish Phase})$$

---

### Q13: What are Bollinger Bands and what does price piercing the outer bands imply?

**Direct Answer for Examiner:**  
"Bollinger Bands consist of a middle 20-day Simple Moving Average bracketed by upper and lower bands positioned two rolling standard deviations ($2\sigma$) away. Under normal distribution assumptions, roughly 95% of closing prices should reside inside the bands. When price pierces above the upper band ($+2\sigma$), the asset is statistically overextended (overbought). When it breaches below the lower band ($-2\sigma$), it is statistically oversold and candidates for mean reversion."

**Technical Deep-Dive:**  
$$\text{Upper Band}_t = \text{SMA}_{20, t} + 2 \times \sigma_{20, t}$$
$$\text{Lower Band}_t = \text{SMA}_{20, t} - 2 \times \sigma_{20, t}$$
* **Bandwidth Squeeze**: When volatility contracts, the distance between upper and lower bands narrows dramatically. This 'squeeze' often precedes a high-volatility directional breakout.
* Our Signal Engine calculates relative position:
  $$\text{Position} = \frac{\text{Close} - \text{Lower}}{\text{Upper} - \text{Lower}}$$
  and issues mean-reversion counter-scores when $\text{Position} \ge 0.90$ or $\le 0.10$.

---

### Q14: How does recursive multi-step forecasting work for ML models like Random Forest?

**Direct Answer for Examiner:**  
"Standard supervised regression models like Random Forest predict only one step ahead ($\hat{P}_{T+1}$). To forecast 7, 15, or 30 days into the future, we use recursive multi-step forecasting: the model predicts day $T+1$, appends this synthetic prediction back into the dataset, dynamically recalculates lag features and rolling stats, and uses those updated features to predict day $T+2$, repeating until the horizon is fulfilled."

**Technical Deep-Dive:**  
```
Step 1:  [Actual Prices up to T]               ──► Predict T+1
Step 2:  [Actual Prices up to T + Pred(T+1)]   ──► Predict T+2
Step 3:  [Actual Prices up to T + Preds(1..2)] ──► Predict T+3
```
* **Trade-off**: Recursive forecasting is computationally straightforward, but forecast errors compound over longer horizons. If day $T+1$ is overestimated, that positive error feeds into the lag features for $T+2$.
* This compounding explains why future confidence intervals widen progressively across the 30-day forecast horizon.

---

### Q15: How does your offline fallback mechanism work using Geometric Brownian Motion?

**Direct Answer for Examiner:**  
"If Yahoo Finance is unreachable due to network failure or rate limits, the system automatically falls back to an offline data generator (`data/sample/generate_sample.py`). Rather than generating static random numbers, it uses a Geometric Brownian Motion (GBM) stochastic differential equation parameterized with real-world drift ($\mu$) and historical asset volatility ($\sigma$). This ensures that all charts, indicators, and ML models remain fully functional during an offline demo."

**Technical Deep-Dive:**  
* Geometric Brownian Motion formulation:
  $$S_t = S_0 \exp\left( \left(\mu - \frac{1}{2}\sigma^2\right)t + \sigma W_t \right)$$
  where $\mu$ is annualized expected return, $\sigma$ is annual volatility, and $W_t \sim \mathcal{N}(0, t)$ is a Brownian Wiener process.
* Parameter configuration in our code:
  * Gold: $\mu = 0.06, \sigma = 0.15, S_0 = \$1,950$
  * Silver: $\mu = 0.04, \sigma = 0.25, S_0 = \$24$
  * USD/INR: $\mu = 0.02, \sigma = 0.06, S_0 = 83.0$
* Generates realistic intraday Open, High, Low, and Volume dynamics anchored to actual business day schedules.

---

### Q16: What is the macroeconomic relationship between USD/INR and domestic Gold prices?

**Direct Answer for Examiner:**  
"India imports almost all of its domestic gold consumption, settled internationally in US Dollars. Consequently, domestic Indian gold prices are driven by two independent factors: the international COMEX gold price and the USD/INR currency exchange rate. If international gold prices stay flat but the Indian Rupee depreciates against the Dollar (USD/INR rises), landed domestic gold prices in India automatically increase. The currency depreciation acts as a built-in tailwind for domestic gold investors."

**Technical Deep-Dive:**  
* The base Indian landed cost equation:
  $$\text{Landed Price (INR)} = \text{COMEX Price (USD)} \times \text{USD/INR Rate}$$
* A domestic investor in India effectively holds an asset with dual exposure: long commodity, long USD / short INR.
* During global crises, international gold often rises while emerging-market currencies (including INR) depreciate against the safe-haven dollar, creating a compounding upward price effect on domestic Indian gold.

---

### Q17: How does your composite Signal Engine aggregate individual rules into a verdict?

**Direct Answer for Examiner:**  
"Our Signal Engine evaluates five distinct quantitative drivers, scores each on a continuous scale from $-1.00$ (bearish) to $+1.00$ (bullish), and computes a normalized weighted average:
1. **SMA Crossover** (Weight: 25%)
2. **RSI Momentum** (Weight: 20%)
3. **MACD Histogram** (Weight: 20%)
4. **Bollinger Band Position** (Weight: 15%)
5. **ML Model Forecast Direction** (Weight: 20%)
If the final score $S_{\text{final}} \ge +0.25$, it issues a **Bullish** verdict; if $\le -0.25$, it issues **Bearish**; otherwise, it remains **Neutral**."

**Technical Deep-Dive:**  
$$S_{\text{final}} = \frac{\sum_{i=1}^5 w_i \cdot s_i}{\sum_{i=1}^5 w_i}$$
* Transparent Explainability: Alongside the composite score, the UI displays each rule's sub-score and a natural-language explanation string (e.g., *'SMA-20 is 1.8% above SMA-50 — bullish crossover'*).
* This provides a complete breakdown showing exactly which indicators contributed to the final recommendation.

---

### Q18: How are COMEX USD prices converted into Indian ₹/10g and ₹/kg benchmarks?

**Direct Answer for Examiner:**  
"COMEX futures are quoted in US Dollars per troy ounce. One troy ounce equals approximately $31.1035$ grams. 
* **Gold**: We divide the price per ounce by $31.1035$ to get price per gram, multiply by 10 to obtain a 10-gram baseline, and multiply by the current USD/INR exchange rate.
* **Silver**: One troy ounce is $0.0311035$ kilograms. We divide the silver USD price by $0.0311035$ and multiply by the USD/INR exchange rate to get the price per kilogram."

**Technical Deep-Dive:**  
$$\text{Gold (₹/10g)} = \left(\frac{\text{Price}_{\text{Gold, USD/oz}}}{31.1035}\right) \times 10 \times \text{Rate}_{\text{USD/INR}}$$
$$\text{Silver (₹/kg)} = \left(\frac{\text{Price}_{\text{Silver, USD/oz}}}{0.0311035}\right) \times \text{Rate}_{\text{USD/INR}}$$
* Viva Tip: Always point out to the examiner that this formula computes the **pure landed international conversion**. Actual retail prices at Indian jewelers trade $5\%\text{--}15\%$ higher due to statutory import customs duty ($\approx 12.5\%$), agriculture cess, $3\%$ GST, and jeweler fabrication charges.

---

### Q19: Why use Joblib instead of raw Python Pickle for model persistence?

**Direct Answer for Examiner:**  
"Joblib is an optimized serialization library specifically engineered for scientific Python objects that contain large NumPy arrays and Scikit-Learn tree ensembles. Unlike standard Python `pickle`, Joblib avoids redundant memory copying, serializes model weights efficiently to disk, and loads large estimators much faster in web applications."

**Technical Deep-Dive:**  
* Scikit-Learn's `RandomForestRegressor` with $B=200$ trees contains millions of floating-point decision thresholds and node arrays.
* Joblib handles internal NumPy memory buffers directly via zero-copy memory mapping (`mmap`), reducing I/O latency when Streamlit caches and reloads serialized estimators.
* Our persistence module (`models/persistence.py`) pairs Joblib files (`.joblib`) with human-readable JSON sidecar metadata documenting training date, Git commit hash, features used, and out-of-sample RMSE.

---

### Q20: What are the main limitations of this system and how would you extend it in industry?

**Direct Answer for Examiner:**  
"Our system has four primary limitations:
1. It relies on daily closing prices rather than high-frequency intraday order books.
2. It excludes unstructured text sentiment from financial news and central bank announcements.
3. Recursive multi-step forecasts experience error compounding across extended horizons.
4. Domestic conversions represent baseline landed prices without local retail tax additions.

In an industrial setting, I would extend this platform by integrating FinBERT for real-time news sentiment analysis, evaluating deep temporal architectures like Temporal Fusion Transformers (TFT), and implementing an automated portfolio backtesting engine with realistic transaction fee modeling."

---

### Summary Tips for Viva Voce Day
* **Confidence & Honesty**: If an examiner asks about a metric or model not implemented in your code (e.g., *"Did you use LSTM?"*), respond directly: *"No, our project deliberately focused on classical econometric and machine learning baselines (ARIMA, Linear Regression, Random Forest) to prioritize mathematical explainability and zero look-ahead bias over black-box deep learning. Deep sequence models are identified in our Future Scope section."*
* **Demonstrate the Code**: Always offer to show the running Streamlit dashboard or run `pytest tests/test_core.py` live in the terminal. Examiners value live, working code above static slide decks.
