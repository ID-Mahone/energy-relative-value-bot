# 📘 Technical & Architecture Documentation

## 1. Environment & Code Standards
- **Python Version:** 3.12.14
- **Strict Typing:** Generics & Type Hints (`list[str]`, `dict[str, float]`, `tuple[...]`) nach Python 3.12 Standard.
- **Container Structure:** Multi-Container-Setup via `docker-compose.yml` (`bot-scheduler` & `bot-dashboard`).

## 2. Core Modules Structure

```
energy-relative-value-bot/
├── app.py                      # Streamlit Dashboard (Live, Backtest, CSS Analytics)
├── main.py                     # Execution Pipeline Manager & ENTSO-E Ingestion
├── docker-compose.yml          # Container Orchestration
├── src/
│   ├── data_fetchers/
│   │   └── gas_fetcher.py      # TTF Natural Gas Futures Fetcher (yfinance)
│   ├── features/
│   │   └── spark_spread.py     # Clean Spark Spread Engine & Rolling Z-Scores
│   ├── models/
│   │   └── signal_engine.py    # Dynamic Kelly Sizing & Signal Logic
│   └── utils/
│       ├── database.py         # SQLite Persistence Engine
│       └── notifier.py         # Telegram Dispatcher
```

## 3. Dynamic Kelly Risk & Sizing Matrix

Der Conviction Delta $\Delta Z$ bestimmt Leverage und Allokation:
17108\Delta Z = (Z_{\text{Power}} - 1.5) + (Z_{\text{CSS}} - 0.5)17108

| Conviction Regime | Delta Threshold | Leverage | Portfolio Allocation |
| :--- | :--- | :--- | :--- |
| **Standard Signal** | $\Delta Z \le 1.0\sigma$ | `1.0x` | `7.5%` |
| **High Conviction** | .0\sigma < \Delta Z \le 2.0\sigma$ | `1.5x` | `12.5%` |
| **Extreme Dislocation** | $\Delta Z > 2.0\sigma$ | `2.0x` | `15.0%` (Hard Limit) |

## 4. Operational Maintenance & Logs
Logs einsehen:
```bash
docker compose logs bot-scheduler --tail=50 -f
```
