# 📘 Technical & Architecture Documentation

## 1. Environment & Code Standards
- **Python:** 3.12 (Docker `python:3.12-slim`), strict type hints, docstrings, no broad `except` blocks.
- **Containers:** `bot-scheduler` (live engine), `bot-dashboard` (Streamlit), `bot-research` (profile `research`).
- **Secrets:** exclusively via environment (`ENTSOE_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DISCORD_WEBHOOK_URL`).

## 2. Module Map (single source of truth per concern)

```
src/
├── config.py                      # ALL trading parameters (live + research)
├── main.py                        # APScheduler daemon (hh:05 XETRA hours, 18:00 health)
├── strategies/pair_rules.py       # Entry direction, exit precedence, |Z| ranking  ← used by live AND backtest
├── features/
│   ├── pair_signals.py            # Ratio z-score, OLS log spread
│   ├── half_life.py               # OU half-life (only implementation)
│   ├── microstructure.py          # Corwin-Schultz (live bars only) + spread smoothing S̄_W
│   ├── polars_spark_spread.py     # Clean Spark Spread + z-score (Polars)
│   ├── weather_veto.py / exposure_matrix.py
├── data_fetchers/
│   ├── market_data.py             # yfinance 1h OHLC, causal hour-grid alignment (ceil), live mask
│   ├── cached_entsoe.py           # ENTSO-E DE-LU day-ahead, incremental cache, 15-min → hourly
│   ├── multi_region_weather.py / gas_fetcher.py
├── execution/hourly_job.py        # Live cycle: exits → |Z|-ranked entries → atomic DuckDB commit
├── research/
│   ├── compare_subsystems.py      # Loaders, pair matrices, simulate_trades()
│   ├── performance.py             # MtM business-day returns, Sharpe, moments, drawdown
│   ├── dsr_calculator.py          # Deflated Sharpe Ratio + fail-closed trial registry
│   ├── walk_forward_holding_cap.py# Trial #2 reproduction
│   ├── walk_forward_decay_stop.py # Purged WF: decay stop + smoothed spread guard
│   ├── roll_spread_crosscheck.py / universe_scanner.py
├── risk/ (kill_switch, timing_guard) · monitoring/health.py · notifications/ · cli/kill_cli.py
app.py                             # Dashboard (DuckDB ledger, trial registry, CSS analytics)
```

## 3. Signal & Risk Rules (`src/strategies/pair_rules.py`)
| Rule | Condition (BUY_PAIR = long A/short B, entered at Z ≤ −Z_entry) |
| :--- | :--- |
| Entry | \|Z\| ≥ 2.4 and \|Z\| < 3.8; candidates ranked by \|Z\| desc before slot allocation |
| REVERSAL | BUY: Z ≥ −0.5 · SELL: Z ≤ +0.5 |
| HARD_STOP | BUY: Z ≤ −3.8 · SELL: Z ≥ +3.8 (direction-aware) |
| DECAY_STOP | holding ≥ T_decay **and** \|Z(t)\| ≥ γ·\|Z_entry\| (disabled until OOS/DSR-validated) |
| TIME_STOP | holding ≥ `MAX_HOLDING_PERIOD_HOURS` |

Exit frame (`EXIT_Z_REFERENCE`): `rolling` (live default) evaluates REVERSAL / HARD_STOP / DECAY_STOP on the
rolling z-score; `frozen` on Z_frozen(t) = (R_t − μ_entry)/σ_entry with the entry-time moments persisted in
DuckDB (`entry_ratio_mean`, `entry_ratio_std`). The frozen frame cannot "converge" through drift of the rolling
mean (mean-drift trap), but it also makes the 3.8σ hard stop a price stop at (3.8 − |Z_entry|)·σ_entry.

Veto chain (live = backtest order): portfolio cap → spread guard (S̄_W vs. threshold) → CSS → weather.

## 4. Research Protocol
1. Chronological 60/40 split + embargo = max holding period (López de Prado 2018).
2. Pair selection, half-life and all parameters calibrated on TRAIN only.
3. Exactly one OOS evaluation per hypothesis, auto-registered via `register_trial()`.
4. DSR (Bailey & López de Prado 2014) on mark-to-market business-day returns.

```bash
# In-sample diagnostics only (full grid, exit-frame x cap attribution, time-stop decomposition).
# Never simulates OOS, never writes the trial log:
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --is-only
# Trial #4 (frozen exits + wall-clock cap 2.5·t½; one registered OOS evaluation):
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop
# live-parity CSS (needs ENTSOE_API_KEY):
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --css-source entsoe
docker compose --profile research run --rm bot-research python3 -m pytest -q
```

## 5. Known Research Limitations
- Bar alignment: venues stamping bars off the full hour (observed: hh:55) are mapped to `ceil(stamp, 1h)`.
  Trials #1/#2 ran on the unaligned grid: every VER.VI pair mixed prices ~55 min apart and its
  Corwin-Schultz spread always carried one forward-filled leg (root cause of the 100 % spread vetoes).
- Weather veto backtest uses realised weather as a perfect 48h forecast (look-ahead) → use Open-Meteo Previous-Runs API.
- Default CSS in research is the legacy equity proxy (comparability with trials #1/#2); `--css-source entsoe` gives live parity.
- OU half-life is measured in bars; since script v3 the holding cap converts it to wall-clock hours
  (H = 2.5 · t½_bars · mean h/bar). Trials #2/#3 used the bars value as hours (cap ≈ 0.7–1.4 t½).

## 6. Operations
```bash
docker compose logs bot-scheduler --tail=50 -f
docker compose exec bot-scheduler python3 -m src.cli.kill_cli --status   # --trip / --reset
```
