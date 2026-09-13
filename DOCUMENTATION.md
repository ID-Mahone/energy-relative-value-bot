# ⚡ Energy Relative Value Trading Bot — Technical Documentation

Automated quantitative relative value and statistical arbitrage trading system for the European Energy Market (EEX / ENTSO-E) and European utility equities.

---

## 1. System Architecture

The pipeline processes high-frequency physical power data, gas/carbon fuel inputs, and utility stock prices to generate mean-reversion and stress-driven trade executions.

    [ ENTSO-E API ]        [ Yahoo Finance API ]
  (Prices, Load, Solar)       (RWE.DE, ENGI.PA)
          │                          │
          └───────────┬──────────────┘
                      ▼
            [ Feature Engine ]
       • Clean Spark Spread (CSS)
       • Residual Load Z-Scores
       • Composite Stress Index
                      │
                      ▼
         [ Statistical Arbitrage ]
       • Pair Trading (RWE / ENGIE)
       • Half-Kelly Position Sizer
                      │
                      ▼
          [ Risk & Execution ]
       • Paper Broker (SL/TP Caps)
       • Telegram Real-Time Notifier
       • Streamlit Dashboard UI

---

## 2. Quantitative Strategy Mechanics

### Composite Energy Stress Index
The signal engine evaluates physical grid tight-market conditions by combining spark spread profitability and supply-demand imbalances:

* **Clean Spark Spread (CSS):**
  CSS = P_Power - (P_Gas / 0.55) - (0.38 * P_CO2)

* **Residual Load Imbalance:**
  Residual Load = Total Load Forecast - (Wind + Solar Forecast)

* **Stress Score:**
  Stress Score = 0.5 * Z_CSS + 0.5 * Z_ResidualLoad

### Statistical Arbitrage Pair Trading
* **Pair:** RWE AG (`RWE.DE`) vs. ENGIE SA (`ENGI.PA`).
* **Logic:** Mean-reversion trading on the co-integrated equity price ratio (RWE / ENGIE).
* **Entry Signal:** Extreme ratio divergence (|Z_Score| > 1.5).

---

## 3. Dynamic Half-Kelly Risk Management

To eliminate the risk of ruin while maximizing long-term logarithmic capital growth, capital allocation per trade is calculated using the Half-Kelly criterion:

* **Target Allocation:** f* = 0.5 * [ (p * b - (1 - p)) / b ]
* $p$: Historical Win Rate (currently 58.3%)
* $b$: Win/Loss Ratio (Avg Win / Avg Loss)
* **Risk Guardrail:** Maximum trade position size is capped at 25% of total portfolio equity.

---

## 4. Pipeline Execution & Modes

### Command Line Interface

Run End-to-End Pipeline in Mock Mode:
`python3 main.py --mode mock`

Run End-to-End Pipeline in Live Mode (Requires ENTSOE_API_KEY in .env):
`python3 main.py --mode live`

### Docker 24/7 Production Deployment

Build and launch containers:
`docker compose up -d --build`

* **Scheduler Service:** Executes daily at 18:00 UTC post Day-Ahead clearing.
* **Streamlit Service:** Interactive dashboard active at `http://localhost:8501`.

---

## 5. Automated Test Suite

Continuous Integration and signal engine verification are enforced via `pytest`:

`export PYTHONPATH=.`
`pytest tests/`