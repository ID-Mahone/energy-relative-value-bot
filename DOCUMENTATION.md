# 📘 Technical & Architecture Documentation

## 1. Environment & Code Standards
- **Python:** 3.12 (Docker `python:3.12-slim`), strict type hints, docstrings, no broad `except` blocks.
- **Containers:** `bot-scheduler` (live engine), `bot-dashboard` (Streamlit), `bot-research` (profile `research`),
  `bot-ais-recorder` (profile `ais`, §4q), `bot-remit-primary` / `bot-remit-tp` (profile `remit`, §4r),
  `bot-signal-engine` / `bot-signal-ais` (profile `signals`, §4t, §4u).
- **Secrets:** exclusively via environment (`ENTSOE_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DISCORD_WEBHOOK_URL`,
  `WEBHOOK_URL`, `AGSI_API_KEY`, `AISSTREAM_API_KEY`, `EEX_DATASOURCE_USER`, `EEX_DATASOURCE_PASSWORD`).

## 2. Module Map (single source of truth per concern)

```
src/
├── config.py                      # ALL trading parameters (live + research)
├── main.py                        # APScheduler daemon (hh:05 XETRA hours, 18:00 health)
├── strategies/pair_rules.py       # Entry direction, exit precedence, |Z| ranking  ← used by live AND backtest
├── features/
│   ├── pair_signals.py            # Ratio z-score, β-weighted log spread ln A − β·ln B, OLS log spread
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
│   ├── compare_subsystems.py      # Loaders, pair matrices (ratio + β-spread), simulate_trades()
│   ├── performance.py             # MtM business-day returns, Sharpe, moments, drawdown
│   ├── dsr_calculator.py          # Deflated Sharpe Ratio + fail-closed trial registry
│   ├── walk_forward_holding_cap.py# Trial #2 reproduction
│   ├── walk_forward_decay_stop.py # Purged WF: decay stop + smoothed spread guard
│   ├── roll_spread_crosscheck.py / universe_scanner.py
├── risk/ (kill_switch, timing_guard) · monitoring/ (health, code_version) · notifications/ · cli/kill_cli.py
├── notifications/alert_manager.py # MODULE 5: TradeSignal → Markdown cards (🚀 / 📉 / ⏸️ / ⚠️), Telegram MarkdownV2, Slack /
│                                  # Teams / Discord webhooks, retries, secret redaction, structured-log fallback (§4t)
├── data/                          # DAILY research path (Phase D1)
│   ├── daily_universe.py          # EUR sleeve (25, 3 groups) = DAILY_RESEARCH_UNIVERSE since #13; UK (3) / US (11) sleeves
│   │                              # deactivated (DAILY_RESEARCH_UNIVERSE_11/_12 = runs 6/7), SLEEVES registry, quote units/FX
│   │                              # for stage 0, EXTENSION_CANDIDATES + INCLUSION_RULE, REGISTERED_MEMBERS, DEV/HOLDOUT
│   ├── daily_fetcher.py           # yfinance 1d → split detection, exact total-return adjustment, quote-currency check,
│   │                              # missing days vs. the currency-sleeve calendar (#12), Parquet + manifest
│   ├── universe_availability.py   # stage-0 availability check of candidates, 2014-2019 only, no price statistics (#11)
│   ├── entsoe_fetcher.py          # FUNDAMENTAL: ENTSO-E A44 day-ahead prices per zone 2014-2026 → hourly UTC grid,
│   │                              # SDAC sequence only, quality flags, publication schedule, Parquet + manifest (§4f)
│   ├── power_zone_mapping.py      # bidding zones as EIC segments (DE-AT-LU → DE-LU 2018) + 25 EUR tickers → zone (§4f)
│   ├── intraday_fetcher.py        # FRONTIER 1: yfinance 1h (730 d) + official 1d bars (auctions, dividends) of the 8 core
│   │                              # generators + ^STOXX50E, Europe/Berlin as delivered (VER hh:55), merge, manifest (§4i)
│   ├── commodity_fetcher.py       # FUNDAMENTAL: EUR daily TTF (TTF=F), EUA (SendeCO2, ICAP cross-check), API2 coal
│   │                              # (MTF=F USD → EUR via ECB), ffill ≤ 3 trading days, available 18:00 CET, as-of join (§4h)
│   ├── futures_fetcher.py         # FRONTIER 2: continuous daily futures series from the verified stores (offline): TTF
│   │                              # front-month + API2 (roll-window changes neutralised), EUA spot as front-Dec proxy,
│   │                              # DE-LU day-ahead baseload as power proxy (tradeable = False), trading grid, manifest (§4j)
│   ├── imbalance_fetcher.py       # FRONTIER 3: ENTSO-E wind/solar A69 forecast (day-ahead A01, intraday A40) vs. A75
│   │                              # actual per type, DE_LU (= DE 10Y1001A1001A83F) / ES / FR 2018-2026, hourly, publication
│   │                              # bounds (DA D-1 18:00, actual MTU end + 1 h), raw cache, point-in-time load (§4k)
│   ├── weather_fetcher.py         # MODUL A: Open-Meteo ERA5 daily mean temperature, 14 metro points → 10 zones
│   │                              # (population weights), local day end + 1 h, raw cache (vintage 2026-09-29), manifest (§4l)
│   ├── benchmark_fetcher.py       # MODUL A: EXH9.DE (STOXX 600 Utilities ETF) / EXSA.DE (STOXX 600 ETF), total return via
│   │                              # the snapshot pipeline, ^STOXX tracking check, manifest (§4l)
│   ├── remit_umm_scraper.py       # CHAPTER 2 / MODULE 1: REMIT UMM - ENTSO-E A80 unplanned unavailability (ZIP of XML),
│   │                              # docStatus A05/A09/A13, offset paging + window split, parser → UmmEvent, real-time
│   │                              # poller (update-axis watermarks, dedupe, fetched_at), JSONL event log, raw cache (§4m)
│   ├── plant_unit_master.py       # CHAPTER 2 / MODULE 2: ENTSO-E master data A95 (units + generation units) / A71
│   │                              # (capacity per unit and year, zone history), 19 zone EICs, EIC check character,
│   │                              # kW quirk, raw cache → versioned extract data/reference/entsoe_unit_master (§4n)
│   └── plant_ownership_registry.py# CHAPTER 2 / MODULE 2: 232 plants > 500 MW (13 zones + 4 Italian poles), real EICs,
│                                  # point-in-time stakes / drawing rights / look-through → 25 EUR tickers, frozen hash (§4n)
│   ├── remit_backfill.py          # CHAPTER 2 / MODULE 3: TP backfill A80/A54 (14 zones × A05/A09/A13, resumable chunks) +
│   │                              # publication-time audit (batch re-stamps 2025-10-07/08, 2025-11-10) (§4o)
│   ├── zonal_load_fetcher.py      # CHAPTER 2 / MODULE 3: ENTSO-E A65 actual total load, 14 zones → TrailingLoadReference (§4o)
│   ├── agsi_fetcher.py            # ALT-DATA 2: AGSI+ gas storage DE/NL/FR/IT (x-key from AGSI_API_KEY), EU4 capacity-weighted
│   │                              # fill, Storage Tightness Index vs. 5-year seasonal mean, available D+1 23:00 CET (§4p)
│   ├── weather_forecast_delta.py  # ALT-DATA 2: Open-Meteo single runs ECMWF IFS HRES (2024-03-14 →) / GFS (2026-04-02 →),
│   │                              # NW-Europe gas-weighted T2m/wind, Δ_t = F_t(t+7) − F_{t−1}(t+7), live --snapshot (§4p)
│   ├── lng_terminal_registry.py   # ALT-DATA 3: 12 NW-European LNG terminals (NL/DE/FR/BE/GB), berth geofences (500 m discs),
│   │                              # approach boxes, FSRU exclusions (IMO/MMSI/name), AIS type 80-89 (84 flagged), vessel
│   │                              # classes by LOA, IGU conversion, frozen hash (§4q)
│   ├── ais_ship_tracker.py        # ALT-DATA 3: aisstream.io WebSocket (AISSTREAM_API_KEY; approach + 72 h follow-up stream)
│   │                              # + NMEA AIVDM decoder (types 1/2/3/5, tag blocks), recording filter, JSONL day log (§4q)
│   ├── eex_direct_remit_client.py # ALT-DATA 4: direct primary REMIT UMM - Nord Pool REST (every version, publicationDate,
│   │                              # 100 ns) + RSS, EEX DataSource getEvent (paid, Basic auth from env, fail-closed),
│   │                              # PrimaryUmmMessage, pollers, backfill, JSONL log, bridge → UmmEvent (§4r)
│   └── entsog_client.py           # MODULE 5: ENTSOG Transparency Platform (free, no key) - hourly Renomination > Nomination
│                                  # at the grid entry of 6 LNG terminals (frozen point registry), max send-out of the next
│                                  # 6 h in MWh/h, every leg × every hour or fail-closed, retries, raw snapshots (§4u);
│                                  # v1.1: 24 h baseline = mean of the 24 complete hours before τ (same answer, fail-closed)
├── analysis/cost_model.py         # purchase taxes (ES/IT/FR FTT, UK SDRT), settlement-date/ticker exact -
│                                  # stage 6 AND engines (#11; IT/FR since #14 = final cost lock before the holdout)
├── analysis/daily_scanner.py      # 7-stage pair scanner on log prices (Phase D2, dev window only, frozen spec v3.1,
│                                  # #11: BH per currency sleeve, no cross-currency pairs, taxes in stage 6;
│                                  # #12: stage-0 coverage calendar per currency sleeve)
├── analysis/scanner_diagnostics.py# near misses per inner fold, exact threshold re-evaluation, unlock analysis,
│                                  # G5 trade projection / count-only simulation (#10, --spec v3.1), per-sleeve counts (#12)
├── analysis/power_lead_lag_analysis.py # FUNDAMENTAL, exploratory (no trial): DA price x_T = B(T+1)/MA20 − 1 vs. EUR
│                                  # sleeve returns - lead-lag lags −1…+3, event study CAR [−1,+5], firm types (§4g)
├── analysis/clean_spark_spread.py # FUNDAMENTAL: CSS/CDS per zone, hourly + daily, fuel known before gate closure,
│                                  # MARGIN_LINKS ticker → margin (§4h)
├── analysis/css_lead_lag_analysis.py # FUNDAMENTAL, exploratory (no trial): margin z20/ΔM vs. returns T+1…T+3,
│                                  # P80/P20 margin-shock event study CAR [−1,+5], BH (§4h)
├── analysis/intraday_auction_impulse.py # FRONTIER 1, exploratory (no trial): DA auction 13:00, x_T = B(T+1)/MA10 − 1,
│                                  # ±20 % → 1h drift 13:00 → 17:30 / T+1 open, costs, placebo, pre-registered verdict (§4i)
├── analysis/commodity_futures_engine.py # FRONTIER 2, exploratory dev backtest (no trial): futures-level CSS / CDS and
│                                  # TTF↔EUA log spread, rolling z (20/60/120), entry 2.0, futures costs, 60/40 + embargo,
│                                  # DSR (N = 14), leg decomposition, tradeability + power check, pre-registered verdict (§4j)
├── analysis/renewable_imbalance_engine.py # FRONTIER 3, exploratory (no trial): window deviation Actual − Forecast
│                                  # (08-12 / 12-16 CET), causal z (60 d), shock A (z ≤ −2) → long RWE/VER/ENGI, shock B
│                                  # (z ≥ +2) → short EDPR/SLR/ERG, 1h 13:00 → 17:30 and EOD T+1/T+2, BH over titles + groups (§4k)
├── analysis/ml_alpha_engine.py    # MODUL A, exploratory (no trial): LightGBM regressor/classifier + ridge on FUND / CTRL /
│                                  # ALL, purged k-fold + purged group TS split (DEV), HOLD walk-forward, rotation null,
│                                  # SHAP + null importance (max-stat FWER), interactions, regimes, verdicts V1-V6 (§4l)
├── features/feature_store.py      # MODUL A: point-in-time daily panel T × 25 names (37 features, decision T 17:15 CET) +
│                                  # hourly zone table, per-family source stamps, perturbation look-ahead check (§4l)
├── features/event_metrics.py      # CHAPTER 2 / MODULE 1: grid shock = unavailable MW / point-in-time mean zonal load,
│                                  # 168 h energy share, revision deltas, descriptive classes, zone state as of τ (§4m)
├── features/exposure_mapper.py    # CHAPTER 2 / MODULE 2: unplanned outage ΔMW → DIRECT VICTIM (owners, −1) and INDIRECT
│                                  # BENEFICIARY (flexible capacity in the zone at τ, +1) hypotheses, frozen SPEC hash (§4n)
├── analysis/remit_event_study.py  # CHAPTER 2 / MODULE 3: REMIT intraday event study = registered TRIAL #6 (consumed
│                                  # 2026-09-30, FAIL): A54 rev 1, credible TP stamp, ΔMW > 0.5 % zonal load, 09:00-17:30,
│                                  # victim short / beneficiary long basket, entry next full 1h bar, CAR → close, DSR N = 6 (§4o)
├── analysis/weather_storage_alpha.py # ALT-DATA 2: ECMWF T+7 forecast shift × EU4 storage tightness → TTF = registered TRIAL #7
│                                  # (consumed 2026-09-30, FAIL): long Δ < −2 °C ∧ STI < 0, short Δ > +2 °C ∧ STI > 0, entry at the
│                                  # settlement of t, ladder exits T+2/3/5, regime-excess criterion, DSR N = 7 (§4p)
├── features/lng_supply_metrics.py # ALT-DATA 3: berth visit → |ΔD| = |D_dep − D_arr| ≥ 1.0 m → LNG_Terminal_Supply_Injection_Event
│                                  # (volume by class, ± GWh, reloads negative), visit ledger, strict as-of aggregation (§4q)
├── features/remit_latency_detector.py # ALT-DATA 4: TP vs. primary IIP latency Δ = TP stamp − IIP stamp of the earliest
│                                  # identical version (unit, window, content levels), summary, exposure hypotheses at
│                                  # the IIP stamp via the frozen mapper (§4r)
├── signals/zscore_engine.py       # Phase D3: daily z-score signals, β-neutral sizing, costs, t+1 fills
├── signals/event_engine.py        # MODULE 5 (alert / paper only): REMIT fast path, AIS draught discrepancy, AGSI+ storage
│                                  # regime → TradeSignal, STI + kill-switch gates, signal log, live REMIT follower (§4t);
│                                  # v2: AIS discrepancy scan = AIS record log × ENTSOG nominations, live AIS follower (§4u);
│                                  # v2.1: relative baseline delta (next 6 h max − 24 h mean) = target spec of trial N = 8
├── macro/trajectory_math.py       # MODULE 6 (alert / paper): haversine / bearing / dead reckoning (math + NumPy), hub /
│                                  # route / port registry (US_GULF, NW_EUROPE, EAST_ASIA, Cape, Panama), ETA mismatch (§4v)
├── macro/pivot_detector.py        # MODULE 6: LngTrajectoryAnalyzer - bounded 48 h memory per MMSI, mid-voyage pivot
│                                  # Asia → NW Europe + floating storage / slow steaming events, frozen SPEC (§4v);
│                                  # v2.2: first report per 10-min bucket, persistent slow-run episodes (§4x)
├── signals/macro_engine.py        # MODULE 6: events → spread TradeSignals (SELL TTF / BUY JKM, SELL TTF M1 / BUY M+1),
│                                  # STI + kill-switch gates, macro signal log, causal replay simulator, CLI (§4v)
├── data/synthetic_ais_generator.py# MODULE 6 TEST DATA (synthetic, §4w): 50 LNG carriers US Gulf ⇄ Tokyo via Cape, 1-min S-AIS,
│                                  # weather detours ≤ 10°, 5 injected pivots + 5 slow-steaming runs, ground-truth manifest
├── analytics/dsr_evaluator.py     # §4w: synthetic TTF / JKM market (forced TTF drift after ground-truth pivots), spread P&L,
│                                  # Sharpe / max DD / hit rate, DSR + PSR + MinTRL via research/dsr_calculator, power curve;
│                                  # §4x: event study (CAR T−24…T+72 h, t / BMP / Patell / bootstrap / sign-flip, Šidák)
├── analytics/macro_replay.py      # §4w: streaming replay of an AIS file (= macro_engine.simulate), vessel-sharded workers,
│                                  # detections vs. injected ground truth (recall, latency, false positives)
├── portfolio/portfolio_engine.py  # Phase D4: max 3 pairs, |Z| priority, ≤ 2 pairs/ticker, equity/cash/exposure/DD (base 20 000 EUR)
├── backtest/inner_walk_forward.py # Phase D4: annual refit, validation 2017-2019, gates G4-G6
├── backtest/holdout_trial.py      # #13: registered holdout trial path A1 (EUR anchor) - pre-flight, --confirm-trial, single use
│                                  # consumed 2026-09-27: DSR 9.0 % → FAIL, locked in code (`HOLDOUT_CONSUMED`, §4d)
├── features/ou_spread.py          # AR(1)/OU fit, native OU z-score, round-trip counter
├── dashboard/components/          # COMMAND CENTER (display only, §4s): maritime_gis (pydeck 3D: 12 terminal geofence columns,
│                                  # AIS carriers with COG/SOG vectors), draft_analytics (draught timeline + injection calculator
│                                  # = detector rule), remit_ticker (unplanned outages, mapper badges, Δ_Latenz vs. TP),
│                                  # storage_monitor (AGSI+ 5-year corridor, STI), signal_feed (module-5 signal log: KPIs,
│                                  # confidence meter + bars, table, §4t) - pure data functions + render_* per tab
└── legacy_fundamentals/           # QUARANTINE: 12 fundamental modules restored verbatim from main/stash (ENTSO-E load/
                                   # generation, veto oracle + EIC map, Open-Meteo archive, gas/CO2, stress index, T+1 DA);
                                   # provenance-checked, never imported by live/research code - audit: docs/FUNDAMENTAL_AUDIT.md
scripts/run_macro_backtest.py      # §4w: synthetic module-6 backtest - generate → replay → detection report → DSR evaluator,
                                   # placebo, cost stress, power curve, Event-Study Significance Report (§4x) (prints /
                                   # JSON report only; no trial registration)
app.py                             # Dashboard / command center: live ledger, terminal tabs (§4s), signal feed (§4t), trial
                                   # registry, CSS analytics
.streamlit/config.toml             # dark terminal theme (palette of src/dashboard/components/common.py)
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
   A full run requires `--confirm-trial` (otherwise exit code 6, nothing is simulated or registered).
4. DSR (Bailey & López de Prado 2014) on mark-to-market business-day returns.
5. IS selection: neighbourhood-averaged Sharpe, **rounded to 6 decimals** before ranking, ties → lower
   complexity (`rank_grid()`); trial #4 selected an inactive decay stop over "off" by one ulp.

Spread model (`--spread-model`): `ratio` = A/B (implicit β = 1, trials #1–#4); `beta` = s_t = ln A − β_IS·ln B
with β_IS from the TRAIN log-OLS (frozen). In `beta` mode z-score, frozen exit frame, half-life/cap and the
leg weights N_A = 2N/(1+β), N_B = β·2N/(1+β) (gross exposure unchanged) all refer to s_t; PnL and MtM are the
exact two-leg PnL. Live (`hourly_job`) still trades the ratio - a validated β trial needs a live port first.

```bash
# In-sample diagnostics only (full grid, spread specification ratio vs. β-spread, IS head-to-head,
# exit-frame x cap attribution, time-stop decomposition). Never simulates OOS, never writes the trial log:
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --is-only
# same, with the IS grid calibrated on the β-weighted log spread:
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --is-only --spread-model beta
# Registered OOS trial (one evaluation, increments N in data/dsr_trial_log.json):
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --confirm-trial [--spread-model beta]
# live-parity CSS (needs ENTSOE_API_KEY):
docker compose --profile research run --rm bot-research python3 -m src.research.walk_forward_decay_stop --css-source entsoe
docker compose --profile research run --rm bot-research python3 -m pytest -q
```

### 4a. Daily research path (Phases D1/D2)
**Status: CLOSED (2026-09-27).** The pre-registered holdout trial A1 failed (7 trades, Sharpe −0.06, DSR 9.0 % < 95 %)
- see §4d "Holdout trial A1 - result and closure"; the next research branch is intraday (§4e).

Pre-registered windows: DEV 2014-01-01 → 2019-12-31 (all design decisions), HOLDOUT 2020-01-01 → today
(one evaluation per registered trial). The scanner refuses any window ending after DEV_END.

```bash
# D1: snapshot data/daily/<YYYY-MM-DD>/ (raw_ohlcv.parquet, adjusted_ohlcv.parquet, manifest.json);
#     default ticker list DAILY_RESEARCH_UNIVERSE: since #13 the 25 EUR names (#12: 25 EUR + 3 UK + 11 US = 39)
docker compose --profile research run --rm bot-research python3 -m src.data.daily_fetcher
# #11: stage-0 availability of the pre-registered candidates (downloads 2014-2019 only, prints no prices/returns)
docker compose --profile research run --rm bot-research python3 -m src.data.universe_availability --save
docker compose --profile research run --rm bot-research python3 -m src.data.daily_fetcher --verify data/daily/<YYYY-MM-DD>
# D2: 7-stage scanner on the latest snapshot (dev window), incl. inner folds and JSON reports
docker compose --profile research run --rm bot-research python3 -m src.analysis.daily_scanner --inner-folds --save
# Near-miss diagnostics (spec v2 = baseline of #7, within-group, 3 inner folds; --verify re-runs the full scanner per variant)
docker compose --profile research run --rm bot-research python3 -m src.analysis.scanner_diagnostics --save --verify
# Diagnostics #10 (spec v3.1 baseline, pre-registered grid, G5 trade projection, count-only simulation at entry 2.4)
docker compose --profile research run --rm bot-research python3 -m src.analysis.scanner_diagnostics --spec v3.1 --targets 4 5 6 7 --simulate --verify --save
```

- Adjustment: split events are detected from the price jump (no double adjustment); dividends use the exact
  total-return factor C_t/(C_t + D_t), so the ex-date return equals (C_t + D_t)/C_{t-1}. Yahoo's Adj Close
  (first-order factor 1 − D_t/C_{t-1}) is only a cross-check.
- Manifest: SHA-256 of both Parquet files, dtype-independent content hashes, fingerprint, library versions,
  per-ticker plausibility report (missing days vs. universe calendar, outliers, OHLC violations, stale runs,
  zero volume, splits, dividends, Adj-Close deviation). Snapshots are immutable (`--overwrite` required).
- Scanner stages (spec v3.1): 0 data (history, coverage ≥ 95 % - since #12 of the ticker's currency-sleeve calendar -,
  median value ≥ 2 m EUR) · 1 Engle-Granger both
  ways, p = min(1, 2·min(p_A|B, p_B|A)) ≤ q (`min_bonferroni`, raw p at the BH level; implied by stage 2, so
  stage 1 only labels pairs that fail before any correction), hedge direction = regression with the smaller
  p · 2 Benjamini-Hochberg q = 0.25 · 3 β ∈ (0.4, 2.2) · 4 β on 3 sub-windows within ±45 % · 5 AR(1)
  t½ ∈ [3, 40] days · 6 target profit ≥ 3 × max(8 bps, CS spread + commission + borrow), priced at the live
  Z_entry 2.4 (`config.Z_ENTRY`; the daily `DAILY_Z_ENTRY` equals it again since #10 - run 5 entered at
  2.1 and captured (2.1 − 0.5)/(2.4 − 0.5) ≈ 84 % of the stage-6 target) · 7 max 2 pairs per ticker.
  Flags: `--allow-cross-group` (pairs across groups), `--eg-pvalue {min,min-bonferroni,max}`,
  `--fdr-q` (BH level, default 0.25), `--hurdle-only` (8 bps floor alone). JSON reports are named per variant
  (`scan_<start>_<end>_<within|cross>_<eg-mode>_q<q>.json`; the name does not carry the spec version, so a v2
  scan overwrote the v1 report of the same variant and snapshot, and a v3.1 scan (q = 0.25) overwrites the v2
  report - archive it first; v3 has q = 0.35 and therefore its own file).
- FDR diagnostics: for every pair rejected at stage 2 the report shows the verdict of stages 3-6 without the
  FDR stage; pairs blocked only by stage 2 are listed with their BH-adjusted p (= smallest q that would admit
  them), plus a cross-fold table.
- Near-miss diagnostics (`scanner_diagnostics`, #7): scans the three inner train windows with spec v2
  (`SCANNER_SPEC_V2_RULES`, the baseline of #7 and of its variants; kept after #8 so that #7 stays reproducible)
  and checks every stage per pair (not only the first failure). Output per fold: top-N near misses (raw EG p
  both ways, 2·min p, BH p, β with sub-window betas, β deviation, t½, profit/cost ratio, the admitting value
  per failed stage), the smallest single-threshold relaxation that yields 3 / 4 / 5 pairs (stage 7 included),
  the loosest per-fold value that reaches the target in every fold, and the pre-defined variants
  `DIAGNOSTIC_VARIANTS` (q 0.30, β stability 40 %, t½ ≤ 60 d, q 0.30 + 40 %). Threshold-only changes are
  re-evaluated exactly on the stored statistics (reject ⇔ p_BH ≤ q); changes of test space, EG mode,
  liquidity or sub-windows are refused. JSON: `scanner_diagnostics_within_min_bonferroni_q0.25.json`.
- Diagnostics #10 (`scanner_diagnostics --spec v3.1`, no scanner rule change): the same analysis on the frozen
  spec v3.1 with its own grid `DIAGNOSTIC_VARIANTS_V31`, fixed in the commit of #10 before any real-data run:
  t½ ≤ 60 d · β (0.3, 2.5) · profit multiple 2.5 · 2.0 · t½ + β · t½ + β + multiple 2.5 · control "q 0.35
  (= v3)" (not a candidate: it re-admits EDP.LS/ENEL.MI, the one pair known to be toxic in the validation
  years, and checks whether the train-only screen flags it). q 0.25 and β stability 45 % stay fixed. Added:
  G5 arithmetic (pairs per fold G5 needs at a trade rate per pair-year, `--rate`, default 1.5 = run 5b),
  a trade projection per variant from train statistics only (pair-years × rate; Σ of the scanner's in-sample
  round trips per year at Z 2.4, an optimistic proxy), the pairs each variant admits or pushes out at stage 7,
  and with `--simulate` (a) the inner-WF trade count N per variant at entry 2.4 - count only, no PnL/Sharpe
  printed; the baseline row reproduces `inner_walk_forward` exactly (test) - and (b) a train-only toxicity
  screen of every newly admitted pair: single-pair simulation on its own train window at entry 2.4 with full
  costs, verdict `toxisch` if IS net ≤ 0 or ≥ 50 % of its exits are hard stops (in-sample PnL is biased
  upwards, so the screen can only reject). JSON: `scanner_diagnostics_v3.1_within_min_bonferroni_q0.25.json`
  (own name; the #7 report keeps its name). Server result (57500db): no candidate variant admits a pair in any
  fold - see §4d, #10 and "G5 universe restriction".
- **Frozen main specification v3.1 (SCANNER_SPEC_VERSION, 2026-09-27, rule change #9):** within-group test
  space, EG `min_bonferroni`, median traded value ≥ 2 m EUR, BH q = 0.25, β ∈ (0.4, 2.2), β stability ±45 %
  (= v3 with q back at 0.25 = v2 with β stability ±45 %). These are the `SelectionRules` defaults; reports
  state whether a run used the frozen spec (`frozen_spec` in the JSON). Earlier specs are kept as constants:
  v3 (#8; inner WF run 4) = q 0.35, ±45 % (`SCANNER_SPEC_V3_RULES`); v2 (#6; inner WF run 3, diagnostics #7)
  = q 0.25, ±30 % (`SCANNER_SPEC_V2_RULES`); v1 (#3; inner WF runs 1/2) = q 0.25, β ∈ (0.5, 2.0), ±20 %
  (`SCANNER_SPEC_V1_RULES`). v3 and v3.1 are threshold-only changes of v2, so the stored #7 statistics
  re-evaluate them exactly (`scanner_diagnostics.reevaluate`). The ±45 % bound is relative to the full-window
  β, so it admits sub-window betas up to a factor 1.45/0.55 ≈ 2.6 apart; a synthetic 0.6 → 1.2 break deviates
  only 34 % and passes v3/v3.1 (`test_subwindow_betas_expose_structural_break`).
- Since #11 (path B, thresholds of v3.1 unchanged): candidate pairs never cross currencies (also with
  `--allow-cross-group`); stage 0 converts the traded value to EUR (Yahoo quote unit, GBp = 0.01 GBP, and the
  static conservative `STAGE0_FX_TO_EUR`: 1 GBP = 1.07 EUR, 1 USD = 0.71 EUR, the lowest EUR value of each
  currency 2014-2019 rounded down - it can only understate non-EUR liquidity); stage 2 runs Benjamini-Hochberg
  per currency sleeve (`SelectionRules.fdr_family = "currency"`; for an EUR-only universe identical to one
  family, so runs 1-5b are unaffected, and adding a sleeve cannot move another sleeve's BH threshold); stage 6
  adds purchase taxes (`src/analysis/cost_model.py`) to the round-trip cost: 1e4·(r_dep + β·r_hedge)/(1 + β)
  with the highest rate of each leg over (window end, window end + 366 d], counting only taxes enacted by the
  window end (no look-ahead on tax law) - ES FTT 0.2 % (0 in every dev-window scan), UK SDRT 0.5 % (50 bps
  per round trip, always). The fetcher stores Yahoo's quote currency per ticker and marks a mismatch with the
  declared unit as `error` (a GBP/GBp mix-up breaks the liquidity conversion and the dividend factor); dividend
  yields < 0.1 % per event are flagged (`suspicious_small_yield`).
- Since #12 (thresholds of v3.1 unchanged): USD sleeve (`US_UTILITY_UNIVERSE`, 11 names, group `us_utilities`) in
  `DAILY_RESEARCH_UNIVERSE`; BH runs in three families (EUR, GBP, USD). Stage-0 coverage is measured against the
  calendar of the ticker's currency sleeve (`SelectionRules.calendar_family = "currency"`: days on which ≥ 50 % of
  the sleeve's tickers printed - the definition of `INCLUSION_RULE`); runs 1-6 used the universe calendar over all
  tickers (`"global"`). Identical for a single-currency universe (runs 1-5b). With sleeves on different exchange
  calendars the universe calendar lets one sleeve's holidays count as missing days of another: with 25 EUR + 3 UK
  + 11 US names, US-only closures (MLK, Presidents' Day, Memorial Day, 4 July, Labor Day, Thanksgiving) enter the
  calendar because 28/39 = 72 % printed, i.e. ≈ 6-7 missing days per year (≈ 2.5 % coverage) for every US name; a
  larger US sleeve would do the same to the EUR names on Easter Monday, 1 May or 26 December. The fetcher checks
  missing days against the same sleeve calendars (`calendar_sleeve` per ticker, `calendar.per_sleeve` in the
  manifest; the universe calendar `calendar` stays for the holdout length). Diagnostics and inner WF print a
  per-sleeve table (pairs per fold, trades; the diagnostics count only).
- Since #14 (final cost lock, thresholds of v3.1 unchanged): stage 6 also prices the IT FTT on every `.MI` leg
  (0.1 %; 0.2 % for settlements from 2026-01-01) and the FR FTT on every `.PA` leg (0.2 % until 2016, 0.3 % from
  2017, 0.4 % for settlements from 2025-04-01), again only as enacted by the window end: a dev-window refit prices an
  IT/FR pair at 0.1 % / 0.3 % per purchase leg, the holdout refit at 2024-12-31 at 0.1 % / 0.3 %, the one at
  2025-12-31 at 0.2 % / 0.4 %. A rate step ends only once its successor is enacted (`until_announced`), so the old
  rate never drops out of a horizon early. Pairs without a `.MI`/`.PA` leg are unchanged.
- Rule change 2026-09-26 (after 0 pairs on real data, dev window only): liquidity 10 → 2 m EUR, EG max → min.
  `min` is anti-conservative (best of two correlated tests: ≈ 8 % instead of 5 % false positives under H0 in
  simulation); `min-bonferroni` (2·min p, ≈ 4 %) is the valid variant of "take the better direction".

### 4b. Daily signal engine (Phase D3, `src/signals/zscore_engine.py`)
- Spread s_t = ln P_dep − β·ln P_hedge − α with the frozen train model (`PairModel`, e.g. from a scanner row).
- z-score: dynamic rolling window W = max(20, ⌈10·t½⌉) (k must be > 5) or native OU z (`zscore_mode="ou"`).
- Rules via `src/strategies/pair_rules.py` (same as live): entry |z| ≥ `DAILY_Z_ENTRY` = 2.4 (not at
  |z| ≥ 3.8), REVERSAL at |z| ≤ 0.5, HARD_STOP at 3.8, TIME_STOP after ⌈2·t½⌉ bars; exits in the frozen entry
  frame by default; re-entry only after |z| was back inside ±2.4. `DAILY_Z_ENTRY` is separate from the live
  `config.Z_ENTRY` (2.4, never changed) and equals it again since #10; inner WF runs 1/3/4/5b used 2.4, run 2
  2.0 (#5/#6), run 5 2.1 (#9).
- Execution: signal at close t → fill at close t+1; costs from the close before the fill; END_OF_DATA
  liquidation at the last close.
- Sizing: gross 10 000 EUR, β-neutral N_dep = G/(1+β), N_hedge = β·G/(1+β) (optional whole shares).
- Costs per round trip: half Corwin-Schultz spread per leg at entry and exit (21-bar median, causal),
  2.50 EUR per order × 4 orders, borrow 50 bps p.a. on the short leg (calendar days / 365), and since #11
  purchase taxes (`EngineConfig.tax_model`, default `DEFAULT_TAX_MODEL`; trade column `transaction_tax`): the
  long leg at the entry fill and the short cover at the exit fill, each at the rate in force on its fill date
  (settlement-date accrual). ES FTT 0.2 % on NTGY.MC, ENG.MC, RED.MC, ELE.MC, IBE.MC, SLR.MC (FER.MC until
  2023-06-16) from trade date 2021-01-14 (in force 2021-01-16, T+2); UK SDRT 0.5 % on every `.L` ticker. The
  portfolio book charges the entry tax with the entry costs (MtM) and the exit tax at the close. Since #14 also
  IT FTT on every `.MI` purchase (0.1 % on-exchange 2014-2025, 0.2 % from settlement 2026-01-01 = trade date
  2025-12-30) and FR FTT on every `.PA` purchase (0.2 % until 2016, 0.3 % from settlement 2017-01-01, 0.4 % from
  settlement 2025-04-01 = trade date 2025-03-28). In 2014-2019 only IT/FR legs are taxed; the Iberian core pairs
  of runs 5b-7 are untaxed. Historical reproductions: `TAX_MODEL_11` (ES FTT, UK SDRT), pinned in
  `INNER_WF_RUN4_ENGINE` / `INNER_WF_RUN5_ENGINE` / `INNER_WF_ENGINE_11` (runs 5b-7).

### 4c. Portfolio engine and inner walk-forward (Phase D4)
- `PortfolioEngine` runs many `PairSchedule`s (pair model + synchronous price frame + entry window) with the
  single-pair rules: max 3 open/pending pairs, slots by |Z| descending (`rank_entry_candidates`), max 2 pairs per
  ticker, one position per pair, entries only inside the schedule's window (positions are managed until exit).
  Exits fill before entries on the same close (a freed slot can be reused). One schedule without limits
  reproduces `simulate_pair` exactly (test).
- Daily book: realized and unrealized PnL (MtM − entry costs − accrued borrow), equity, cash, gross/net exposure,
  open pairs, drawdown; returns = Δequity / capital base (default `DEFAULT_CAPITAL_BASE_EUR` = 20 000 EUR since
  #6; runs 1/2: 30 000 EUR). With 3 pairs × 10 000 EUR gross the book can run 1.5× gross leverage. The base is
  a constant divisor: it rescales returns and drawdown in %, but leaves the Sharpe ratio (G4) and the trade
  count (G5) unchanged (test `test_capital_base_scales_returns_but_not_sharpe`).
- `inner_walk_forward`: refit of the frozen scanner at the end of 2016/2017/2018, trading 2017/2018/2019, all
  positions liquidated on 2019-12-31 (DEV_END); in-sample reference Sharpe per fold. Defaults since #10
  (= run 5b): `INNER_WF_RULES` (= `SelectionRules()`, frozen spec v3.1, within-group test space),
  `INNER_WF_ENGINE` (entry 2.4), `INNER_WF_CAPITAL_EUR` (20 000 EUR); runs 1/2 are reproducible with explicit
  `rules` (`SCANNER_SPEC_V1_RULES`) / `portfolio` arguments, run 5 with `INNER_WF_RUN5_ENGINE` (entry 2.1),
  run 4 with `INNER_WF_RUN4_RULES` (spec v3) + `INNER_WF_RUN4_ENGINE` (entry 2.4), run 3 with
  `INNER_WF_RUN3_RULES` (spec v2, cross-group) + the same engine. The report JSON (`inner_wf_2017-2019.json`)
  is overwritten by every run - archive it per run.
- Binding gates: G4 Sharpe > 0.8 · G5 ≥ 30 trades and ≥ 50 projected holdout trades · G6 MaxDD < 15 % and
  recovery (trough → new high) < 120 trading days. Informative plan checks: Sharpe > 0 in ≥ 2/3 years, no pair
  > 40 % of net PnL, Sharpe ≥ 1.09 (needed in the holdout for DSR ≥ 95 %).

```bash
docker compose --profile research run --rm bot-research python3 -m src.backtest.inner_walk_forward --save
```

### 4d. Rule-change protocol and inner walk-forward runs (dev window only, no holdout contact)

| # | Date | Trigger | Change | Commit |
|---|---|---|---|---|
| 0 | 2026-09-26 | before data contact | initial rules | f281ea3 |
| 1 | 2026-09-26 | scanner run 1: 0 pairs | liquidity 10 → 2 m EUR; EG max → min; `--allow-cross-group` | ca1761e |
| 2 | 2026-09-26 | scanner run 2: 45/45 pairs failed at BH | `--fdr-q`, FDR bottleneck diagnostics | a93bd61 |
| 3 | 2026-09-26 | evaluation G1-G3 | freeze spec v1: within-group, `min_bonferroni`, 2 m EUR, q = 0.25 | 3735769 |
| 4 | 2026-09-26 | before the inner WF (no results seen) | gates G4-G6 redefined | c2a24b7 |
| 5 | 2026-09-26 | inner WF run 1: G4 ❌ (Sharpe 0.48), G5 ❌ (6 trades) | daily entry 2.4 → 2.0 (`DAILY_Z_ENTRY`, live `Z_ENTRY` unchanged); inner WF cross-group (`within_group_only=False`) | 0a01856 |
| 6 | 2026-09-26 | inner WF run 2: 11 trades, costs 32.1 % of gross PnL, Ø net +30 EUR/trade (run 1: +88), 1 pair per fold (RED.MC/ENG.MC) | scanner spec v2: β (0.5, 2.0) → (0.4, 2.2), β stability ±20 % → ±30 %; daily entry back to 2.4; capital base 30 000 → 20 000 EUR; cross-group, q = 0.25, `min_bonferroni` unchanged | 0810736 |
| 7 | 2026-09-27 | inner WF run 3: the β relaxation had no effect in cross-group mode, stage 2 (BH over m = 153 pairs) blocks | **no rule change** - near-miss diagnostics `scanner_diagnostics` for the within-group test space (spec v2, q = 0.25, `min_bonferroni`, m ≈ 45); grid variants fixed before any real-data run. Stage-1 documentation corrected (raw p ≤ q, not 0.05; code unchanged). Results: see #8 | f5c4251 |
| 8 | 2026-09-27 | diagnostics #7 (server run): cointegration is not the bottleneck (e.g. EDP.LS/NTGY.MC EG p < 0.006 in all folds); stage 4 blocks, β drift 35-42 % over the regulatory phases 2014-2018 | **scanner spec v3:** β stability ±30 % → ±45 %, BH q 0.25 → 0.35 (neither value is one of the pre-defined variants q 0.30 / 40 %); within-group test space, β ∈ (0.4, 2.2), `min_bonferroni`, 2 m EUR, daily entry 2.4, capital base 20 000 EUR unchanged; inner WF back to within-group (`INNER_WF_RULES` = `SelectionRules()`; runs 2/3: cross-group). Goal: EDP.LS/NTGY.MC as second core pair next to RED.MC/ENG.MC. Diagnostics stay on v2 (#7 reproducible) | 738f4de |
| 9 | 2026-09-27 | inner WF run 4 (server): EDP.LS/NTGY.MC 100 % win rate, +800.49 EUR net; EDP.LS/ENEL.MI (fold 2017, BH p > 0.25, admitted only by q = 0.35) −377.84 EUR and lowers the Sharpe ratio | **scanner spec v3.1:** BH q 0.35 → 0.25 (level of v1/v2); β stability ±45 %, within-group, β ∈ (0.4, 2.2), `min_bonferroni`, 2 m EUR unchanged (v3.1 = v2 with β stability ±45 %). Daily entry `DAILY_Z_ENTRY` 2.4 → 2.1 (live `Z_ENTRY` 2.4 unchanged; scanner stage 6 still priced at 2.4); capital base 20 000 EUR unchanged. Goal: more trades on the two core pairs towards G5 without the margin loss of run 2 (entry 2.0). Run 4 reproducible via `INNER_WF_RUN4_RULES` + `INNER_WF_RUN4_ENGINE` | ac768ce |
| 10 | 2026-09-27 | inner WF run 5 (server, reported): entry 2.1 turned EDP.LS/NTGY.MC from +800.49 EUR (run 4, entry 2.4, 100 % win rate) into −957 EUR net; comparison run 5b (v3.1, entry 2.4, reported): 9 trades on 2 pairs per fold, +1 329 EUR net, Sharpe ≈ 0.85-0.90 → G4 ✅, G5 ❌ (9 < 30 trades, ≈ 20 < 50 projected holdout trades) | **Daily entry `DAILY_Z_ENTRY` 2.1 → 2.4** (= live `Z_ENTRY` = runs 1/3/4; scanner stage 6 is priced at the traded entry again); scanner spec v3.1, capital base 20 000 EUR and gates **unchanged**; run 5 reproducible via `INNER_WF_RUN5_ENGINE`. **Diagnostics #10** (no scanner rule change): `scanner_diagnostics --spec v3.1` with a grid fixed in this commit before any real-data run (t½ ≤ 60 d · β (0.3, 2.5) · profit multiple 2.5 / 2.0 · combinations · control q 0.35 = v3), train-only trade projection, count-only inner-WF simulation at entry 2.4 and a train-only toxicity screen of newly admitted pairs (IS net ≤ 0 or ≥ 50 % hard stops). G5 arithmetic (data-free, at the reported 1.5 trades per pair-year, holdout 6.73 years): G5 needs ≥ 6.67 pairs per fold, i.e. 7 in every fold; 4 / 5 / 6 pairs → 18 / 22.5 / 27 expected trades → G5 ❌ unless the added pairs trade ≥ 2.5 / 2.0 / 1.67 times per year. **Server results (code 57500db; diagnostics tool of f5c4251, extended in #10):** no candidate variant admits an additional pair in any fold - every rejected pair fails at stage 2 (BH p > 0.25) or stage 4 (β drift 49-133 % vs. ±45 %), none only at stage 3, 5 or 6, so t½ ≤ 60 d, β (0.3, 2.5) and profit multiple 2.5 / 2.0 (alone or combined) are inert; with identical pair sets the count-only N is 9 in every candidate variant and the toxicity screen has no new pair to screen (control q 0.35: not reported here). The 18-ticker EUR universe (server count) yields exactly 2 core pairs, EDP.LS/NTGY.MC and ENG.MC/RED.MC. Run 5b confirmed with the #10 defaults: N = 9, net +1 329.57 EUR (+6.65 % on 20 000 EUR over 3 years), Sharpe ≈ 0.85-0.90 → G4 ✅, G5 ❌, G6 ✅. No grid threshold is adopted (none changes the pair set); G5 is out of reach in this universe → "G5 universe restriction" and "Holdout paths" below | 57500db (results: docs commit after it) |
| 11 | 2026-09-27 | #10: G5 universe restriction (2 pairs per fold, G5 needs 7); holdout path decision, before any holdout contact | **Path B, step 1 - no selection threshold of v3.1 changed.** (a) Cost model `src/analysis/cost_model.py`, used by scanner stage 6 *and* the D3/D4 engines: ES FTT 0.2 % on purchases of NTGY.MC, ENG.MC, RED.MC, ELE.MC, IBE.MC, SLR.MC (FER.MC until 2023-06-16) from 2021-01-16 (accrual at T+2 settlement → trade date ≥ 2021-01-14), UK SDRT 0.5 % on every `.L` purchase; long leg taxed at entry, short leg at the cover; stage 6: 1e4·(r_dep + β·r_hedge)/(1 + β) at the highest rate over (window end, +366 d], only taxes enacted by the window end; engines: trade column `transaction_tax`. (b) UK sleeve CNA.L, NG.L, SSE.L (group `uk_utilities`, GBP, quoted in GBp) → `DAILY_RESEARCH_UNIVERSE` (25 EUR + 3 UK) is the default of D1/D2/diagnostics/inner WF; stage-0 liquidity in EUR (GBp → GBP, static conservative FX 1.07 EUR/GBP, 0.71 EUR/USD); no cross-currency pairs; BH per currency sleeve (`fdr_family="currency"`, = one family for the EUR-only runs 1-5b). (c) Fetcher: Yahoo quote currency checked against the declared unit (mismatch = `error`), dividend yields < 0.1 % flagged. (d) `EXTENSION_CANDIDATES` (8 EUR, 4 UK, 29 US) + `INCLUSION_RULE` committed in c0e502b *before* the availability check (`universe_availability`: 2014-2019 only, stage-0 metrics only). Local run: 39/44 names pass stage 0 (all 7 UK and 29 US names, 3 of 8 EUR candidates) - see "Rule change #11" below. No EUR result 2017-2019 changes (no tax in force, same BH family); gates, spec v3.1 thresholds, entry 2.4, capital base unchanged; trial log N = 4 | c0e502b (results: docs commit after it) |
| 12 | 2026-09-27 | inner WF run 6 (server, reported): UK sleeve (3 names = 3 candidate pairs) selects 0 pairs; EUR pairs as in run 5b (net +1 329.57 EUR, win rate 88.9 %) → G5 ❌ unchanged | **Path B, step 2 - USD sleeve; no selection threshold of v3.1 changed.** (a) `US_UTILITY_UNIVERSE` = NEE, SO, DUK, AEP, SRE, D, EXC, XEL, PEG, ED, WEC (user's choice of liquid XLU top holdings; a subset of the 29 US names registered in #11, all stage-0 eligible there), one group `us_utilities`, USD quotes, 55 within-sleeve pairs; `DAILY_RESEARCH_UNIVERSE` = 25 EUR + 3 UK + 11 US = 39 names is the default of D1/D2/diagnostics/inner WF (#11 default kept as `DAILY_RESEARCH_UNIVERSE_11`; run 6 reproducible with it and `INNER_WF_RUN6_RULES`). (b) BH q = 0.25 in three separate families (EUR, GBP, USD; mechanism of #11). (c) Stage-0 coverage against the currency-sleeve calendar (`calendar_family="currency"`; runs 1-6: universe calendar) - the stage-0 analogue of (b). (d) Fetcher missing-day check against the sleeve calendar. (e) Per-sleeve tables in diagnostics (count only) and inner WF. No US purchase tax (SEC/FINRA fees ≈ 0.2 bps of sales, not modelled). Gates, entry 2.4, capital base, cost model otherwise unchanged; trial log N = 4. Committed before the first scan of any US name | b5d23a8 (results: docs commit after it) |
| 13 | 2026-09-27 | inner WF run 7 (server, reported): 32 trades, Sharpe 0.28 → G4 ❌; USD sleeve 23 trades, −646.07 EUR, win rate 39.1 %; EUR sleeve unchanged (9 trades, +1 329.57 EUR, win rate 88.9 %) | **Stopping rule of #12 applied: path B abandoned, path A (variant A1) fixed for the one holdout trial - no threshold, engine, cost-model or gate change.** (a) `DAILY_RESEARCH_UNIVERSE` = the EUR sleeve alone (`EU_UTILITY_UNIVERSE`, the universe of runs 1-5b, default of D1/D2/diagnostics/inner WF); UK and US sleeves deactivated, not deleted (`DAILY_RESEARCH_UNIVERSE_12` reproduces run 7, `_11` run 6; `SLEEVES` stays the registry, `ACTIVE_SLEEVES = ("EUR",)`; the fetcher checks the quote unit of every registered name via `REGISTERED_MEMBERS`). (b) Holdout trial `src/backtest/holdout_trial.py` (A1 as pre-registered in #11: annual refit v3.1, entry 2.4, 2020-01-01 → snapshot end, DSR ≥ 95 % with N from the log; pre-flight on metadata only, `--confirm-trial`, expected prior N = 4, single use, registration before any result is shown). (c) Scanner `HoldoutUnlock`: bounded permission for the holdout refit windows, created only by the trial. No dev-window run, no holdout contact; trial log N = 4 | 2534886 |
| 14 | 2026-09-27 | open item 1 before `--confirm-trial` (#13): IT/FR FTT missing in the cost model, 10 of the 25 holdout names Italian or French | **Final cost lock before the holdout - no threshold, engine, universe or gate change.** `DEFAULT_TAX_MODEL` + IT FTT on every `.MI` purchase (0.1 % on-exchange 2014-2025, **0.2 % from 2026-01-01**, L. 199/2025) and FR FTT on every `.PA` purchase (0.2 % until 2016, 0.3 % from 2017-01-01, 0.4 % from 2025-04-01), dated at settlement (T+2: trade dates from 2025-12-30 / 2025-03-28 pay the new rate); stage 6 counts a rate step only once enacted (`until_announced`); engines charge the rate of each fill. Historical engines pinned to `TAX_MODEL_11` (runs 4/5; `INNER_WF_ENGINE_11` = runs 5b-7). Holdout: pre-flight FTT warning gone, rate schedule printed, report adds `trades_with_it_fr_leg`. Deviations from the task spec (IT doubling 2026, FR 0.2 % before 2017, settlement dating) see "Rule change #14". Dev window: Iberian core pairs untouched - local check N = 9 under both registries, trade frames bit-identical, all refit stage verdicts identical; tests 185 passed; trial log N = 4 | 0d157e2 |
| 15 | 2026-09-27 | **holdout trial A1** (server, `--confirm-trial`, registered as trial N = 5): 7 trades, Sharpe −0.06, net −125.22 EUR, **DSR 9.0 % < 95 %** | **No rule change - pre-registered consequence applied: the EUR-only daily hypothesis is closed.** Holdout 2020-2026 consumed for the EUR sleeve, no re-run with other settings; code-level lock `HOLDOUT_CONSUMED` (pre-flight exit 8, `run_holdout` raises - independent of the local trial log); next research branch intraday 1H / 15M under a new pre-registration (§4e) | 752ed9f |

| Run | Scanner | Test space | Entry | Capital base | Trades | Ø net / trade | Result |
|---|---|---|---|---|---|---|---|
| 1 | v1 | within-group | 2.4 | 30 000 | 6 | +88 EUR | Sharpe 0.48, win rate 83.3 %, MaxDD −1.72 % → G4 ❌, G5 ❌, G6 ✅ |
| 2 | v1 | cross-group | 2.0 | 30 000 | 11 | +30 EUR | costs 32.1 % of gross, 1 pair per fold → G5 ❌ |
| 3 | v2 | cross-group | 2.4 | 20 000 | n/r | n/r | β relaxation without effect: stage 2 (BH, m = 153) blocks (reported; report not archived here) |
| 4 | v3 | within-group | 2.4 | 20 000 | n/r | n/r | EDP.LS/NTGY.MC 100 % win rate, +800.49 EUR net; EDP.LS/ENEL.MI (fold 2017) −377.84 EUR, lowers the Sharpe ratio (total metrics and gates reported on the server; report not archived here) |
| 5 | v3.1 | within-group | 2.1 | 20 000 | n/r | n/r | EDP.LS/NTGY.MC −957 EUR net (run 4 at entry 2.4: +800.49 EUR, 100 % win rate) → entry back to 2.4 (#10) (reported; totals and report not archived here) |
| 5b | v3.1 | within-group | 2.4 | 20 000 | 9 | +147.73 EUR (1 329.57 / 9) | 2 pairs per fold (EDP.LS/NTGY.MC, ENG.MC/RED.MC); net +1 329.57 EUR (+6.65 % on the base over 3 years, ≈ 2.2 % p.a.), Sharpe ≈ 0.85-0.90 → G4 ✅ (margin 0.05-0.10), G5 ❌ (9 < 30 trades ≈ 1.5 per pair-year; 20.2 < 50 projected holdout trades), G6 ✅; EDP.LS/NTGY.MC ≈ +800 EUR ≈ 60 % of net → plan check "no pair > 40 %" ❌ (informative). Confirmed on the server with the #10 defaults (57500db; count-only baseline = inner WF); report not archived here |
| 6 | v3.1 + #11 | within-group, EUR + UK | 2.4 | 20 000 | 9 (EUR) | +147.73 EUR (EUR) | UK sleeve 0 pairs (3 names = 3 candidate pairs); EUR pairs as in 5b: net +1 329.57 EUR, win rate 88.9 % (= 8/9) → G5 ❌ unchanged (reported on the server; report not archived here) |
| 7 | v3.1 + #12 | within-group, EUR + UK + US | 2.4 | 20 000 | 32 (EUR 9, GBP 0, USD 23) | +21.36 EUR (683.50 / 32); EUR +147.73, USD −28.09 | Sharpe 0.28 → **G4 ❌** (stopping rule of #12 → #13, path A). **EUR sleeve: 9 trades, +1 329.57 EUR, win rate 88.9 % (8/9)** - identical to 5b/6. **USD sleeve: 23 trades, −646.07 EUR, win rate 39.1 % (9/23).** GBP 0 pairs. Portfolio net +683.50 EUR (+3.42 % on the base over 3 years), win rate 53.1 % (17/32); G5 count criterion met (32 ≥ 30; 32/3 × 6.73 ≈ 72 ≥ 50 projected); G6 not reported. First PnL look at the USD sleeve, eighth look at EUR 2017-2019 (reported on the server; report not archived here) |

Assessment: #4 was fixed before any result was seen. #5 and #6 were made after seeing results of the same
validation window 2017-2019, so every further run is another look at it and a gate pass is weaker evidence than
a first-run pass. None of this touches the holdout (DSR trial log N stays 4); the holdout DSR stays binding.
The capital base in #6 changes no gate input except the drawdown in % (G6).
#7 changes no rule. Any threshold chosen from its output is the next rule change after looking at results and
needs its own row; relaxing q admits more false discoveries by construction (q = 0.30: up to 30 % of the
selected pairs may be spurious).
#8 is such a change: both thresholds were chosen from the diagnostics of the same folds 2017-2019, and q was
relaxed beyond what the reported bottleneck (stage 4) requires - with q = 0.35 up to 35 % of the stage-2
survivors may be spurious in expectation. Run 4 is the fourth look at the validation window; a gate pass is
weak evidence, the holdout DSR stays binding (trial log N unchanged at 4).
#9 was chosen from the per-pair PnL of run 4 on the same folds: q was set so that the losing pair
EDP.LS/ENEL.MI drops out, and the entry was lowered after seeing the core pairs trade profitably. Removing a
pair because of its realised validation loss is selection on the outcome; returning to q = 0.25 restores the
pre-registered level of v1/v2 (a tightening of the test), but it does not undo the look at the result. At
entry 2.1 the reversion captured per trade falls from 1.9σ to 1.6σ (−16 %) at unchanged cost per trade (run 2
at 2.0: costs 32.1 % of gross PnL). With two core pairs the plan check "no pair > 40 % of net PnL" can hardly
pass. Run 5 is the fifth look at the validation window; a gate pass is weak evidence, the holdout DSR stays
binding (trial log N unchanged).
Test status of #9: the full suite was not run locally (no statsmodels/pyarrow, PyPI blocked in the sandboxes).
Partial run (Python 3.11, statsmodels/yfinance as import-only stubs that raise on use): 36 of 52 tests in
test_zscore_engine / test_portfolio_engine / test_daily_scanner / test_scanner_diagnostics /
test_inner_walk_forward pass, incl. the changed spec-constant and entry-threshold tests; the 16 snapshot-based
tests (incl. the changed inner-WF and scanner-CLI tests) stop at the missing parquet engine before any assertion;
the other test modules were not run.
#10 returns the daily entry to 2.4 after seeing run 5 at 2.1 - again a decision after looking at the
validation window (sixth look). Unlike #5 and #9 it goes back to the value fixed before the daily path saw data
(live `Z_ENTRY`, runs 1/3/4), so it removes a degree of freedom instead of adding one; the pass of G4 in run 5b
is still weak evidence. Two cautions on the reported numbers: one pair swung by ≈ 1 757 EUR for a 0.3σ change
of the entry, so its PnL rests on a handful of trades (a 100 % win rate on 4-5 trades has a 95 % Clopper-Pearson
lower bound of 40-48 %); and with 3 years of daily returns the standard error of an annualised Sharpe ratio near
0.85 is ≈ √((1 + SR²/2)/3) ≈ 0.67, so G4 at 0.85-0.90 vs. 0.80 is not distinguishable from a fail.
G5 is the binding problem and it is arithmetic, not statistics: at ≈ 1.5 trades per pair-year the target of
4-6 pairs per fold yields 18-27 trades; G5 needs ≥ 7 pairs in every fold (or new pairs trading ≥ 2.5 / 2.0 /
1.67 times a year for 4 / 5 / 6 pairs). The #10 grid relaxes quality for quantity by construction: t½ ≤ 60 d
admits slower pairs (fewer round trips per year, time stop up to 120 bars, z window W = 10·t½ up to 600 bars),
so they add less to N than their count suggests; β (0.3, 2.5) admits more asymmetric hedges; a profit multiple
below 3 admits pairs whose target profit covers the estimated round-trip cost less than 3× (execution reality).
q and β stability were deliberately left out (q 0.35 re-admits EDP.LS/ENEL.MI; the stability bound was relaxed
twice). The grid and the toxicity screen are fixed in this commit, before any real-data run; a threshold chosen
from their output is rule change #11 with its own row. If no variant reaches G5 without pairs the train-only
screen flags, lowering G5 after the fact would be gate-shopping; the honest reading is that the within-group EUR
universe at entry 2.4 is too sparse for the planned holdout power, and the lever is breadth (open decision:
non-EUR utilities with FX) rather than looser tests. None of this touches the holdout (trial log N = 4).
Test status of #10: the full suite was not run (no PyPI access in the sandboxes, snapshot only on the server).
Sandbox run on Python 3.11 / pandas 3.0.2 with sandbox-only shims outside the repository (statsmodels `coint`
re-implemented after statsmodels - AEG, AIC lag selection, MacKinnon p-values; parquet via pickle; yfinance
import-only): all 65 tests of test_zscore_engine, test_portfolio_engine, test_daily_scanner,
test_scanner_diagnostics, test_inner_walk_forward and test_daily_fetcher pass (6 new, incl. "the count-only
simulation reproduces `inner_walk_forward` for every variant"); test_risk_engine / test_ops / test_live_sync /
test_clean_pipeline fail only on missing polars / duckdb / app.py, unchanged vs. the baseline before #10.
Run the full suite in Docker before the diagnostics.

#### G5 universe restriction (result of diagnostics #10, server run on 57500db)
The binding constraint is the universe, not a threshold. With spec v3.1, entry 2.4 and the within-group test
space, the 18-ticker EUR universe (server count; `daily_universe.py` lists 25 members - the difference, presumably
stage-0 drop-outs, is not itemised here) supports exactly 2 pairs per fold: EDP.LS/NTGY.MC and ENG.MC/RED.MC.
Every other pair fails at stage 2 (no cointegration evidence after BH at q = 0.25) or stage 4 (β drift 49-133 %
between sub-windows) - the two stages that decide whether a stable relation exists at all. The quantity levers of
the #10 grid (stages 3, 5, 6) bind no pair, so no admissible relaxation adds a trade.
- Arithmetic: 2 pairs × 1.5 trades per pair-year → 9 trades in 2017-2019 and 9/3 × 6.74 ≈ 20 projected holdout
  trades vs. G5 ≥ 30 and ≥ 50. The dev count binds: G5 needs 30/(3 × 1.5) = 6.67, i.e. 7 pairs in every fold.
- Every route to G5 inside this universe is closed by earlier evidence or by protocol: (a) stage 2 beyond
  q = 0.25 (q 0.35 re-admitted EDP.LS/ENEL.MI, −377.84 EUR in run 4); (b) a third relaxation of stage 4
  (±20 → 30 → 45 %; the nearest stage-4 miss at 49 % is 4 pp above the bound - that is the temptation, not an
  argument); (c) a lower entry (run 2 at 2.0: costs 32.1 % of gross; run 5 at 2.1: core pair +800 → −957 EUR);
  (d) lowering G5 after seeing the result (gate-shopping).
- Reading: G5 ❌ is a power verdict, not a verdict on the signal. G4 ✅ / G6 ✅ on 9 trades are weak evidence
  (Sharpe SE ≈ 0.67 over 3 years, ≈ 60 % of the net PnL from one pair, sixth look at the window). G5 stays ❌ and
  binding; neither path below changes a gate.
- Concentration: all four core tickers are Iberian (PT/ES), so the 2-pair book is one regulatory and political
  regime, and the holdout contains Iberian events that hit these names or their markets (IFM's partial tender
  offer for Naturgy 2021, Iberian gas price cap 2022-23, Spanish temporary energy levy 2023-24).
- Cost-model gap for any holdout run: the daily cost model (§4b) has no financial transaction tax. Spain levies
  0.2 % on acquisitions of shares of Spanish companies with market cap > 1 bn EUR since 2021-01-16 (NTGY.MC,
  ENG.MC, RED.MC; taxed purchases = long entry and short cover): ≈ 20 EUR per round trip on ENG.MC/RED.MC and
  ≈ 10 EUR on EDP.LS/NTGY.MC (Spanish leg only) at 10 000 EUR gross, i.e. 7-14 % of the dev Ø net of 147.73 EUR
  per trade. Implement it date-aware (effective date), so the dev results 2017-2019 stay unchanged; the IT/FR
  FTTs (already in force in the dev window) are missing too but touch neither core pair. Fix before the trial.
  → Done for Spain (and UK SDRT added) in #11; IT/FR done in #14.

#### Holdout paths (decided in #11: path B; path B failed in run 7 → #13: path A, variant A1)
Common to both: one registered holdout trial (`dsr_trial_log.json` N 4 → 5), spec v3.1, entry 2.4, capital base
20 000 EUR, gates and DSR criterion (holdout Sharpe ≈ 1.09 for DSR ≥ 95 %, N = 5, T ≈ 1 700) unchanged, Spanish
FTT in the cost model (IT/FR FTT added in #14). The holdout is single-use: a second trial on 2020-2026 after the first has been seen is
contaminated for every pair the first one traded.

**Path A - holdout trial on the focused 2-pair anchor (EUR universe as is).**
- Scope: 2020-01-01 → snapshot date, expected N ≈ 20 trades (1.5 × 2 pairs × 6.74 years). G5 stays ❌ and is
  recorded as a knowingly underpowered trial - not waived, not lowered.
- Pre-registration choice: A1 = annual refit of the frozen v3.1 scanner at every year-end 2019-2025 (the procedure
  the inner WF validated; a core pair may drop out, e.g. on β drift in 2022) vs. A2 = fixed pair list with β/α
  frozen from DEV (not what the gates tested; fixing the pairs selects them from the dev result, and a 2019 β
  carried through 2022 is exactly the risk stage 4 guards against). If A, then A1.
- Power: the dev Sharpe 0.85-0.90 is below the ≈ 1.09 the holdout needs. Even if it were the true Sharpe
  (optimistic after six looks), P(holdout Sharpe ≥ 1.09) ≈ 30-34 % (SE ≈ 0.45 over 6.74 years, normal
  approximation; ≈ 20 lumpy trades make the tails fatter). Most likely outcome: DSR ❌, which cannot separate
  "no edge" from "too few trades"; a pass would be strong evidence.
- Pro: little new code (FTT), fast, a direct falsification test of the hypothesis as it stands.
  Con: spends the holdout on a test with ≈ 1/3 power, 2 pairs in one regime, and takes the clean holdout of the
  EUR sleeve away from path B.

**Path B - extend the universe by UK/US utilities (with FX handling) before the holdout trial.**
- Scope: new currency-homogeneous groups (UK, US utilities); ticker list, groups and inclusion rule committed
  before the first data contact (like #0); frozen spec v3.1 applied unchanged (any new threshold = own rule
  change); D1 → D2 → inner WF 2017-2019 on the extended universe with G4-G6 unchanged; then one holdout trial.
  For the new tickers the inner WF is a first look (v3.1 was tuned on EUR folds only); the EUR sleeve keeps its
  six looks.
- G5 target: ≥ 5 additional pairs per fold that pass stages 2 and 4 unchanged (7 in total). Whether breadth
  delivers this is empirical; a larger within-group BH family does not guarantee more discoveries.
- FX: inside a currency-homogeneous group the spread ln P_A − β·ln P_B uses local prices, so the signal is FX-free;
  no cross-currency pairs. The EUR book carries per open pair the net local exposure G·(1 − β)/(1 + β)
  (β-neutral ≠ currency-neutral: 25 % of gross at β = 0.6) plus accumulated local PnL and cash; hedge that amount
  with FX forwards/futures reset at entry/exit (cost ≈ rate differential on a small notional) and translate MtM
  with an FX fix published before the local close (causal).
- Execution reality: UK stamp duty / SDRT 0.5 % on every purchase of UK shares (long entry and short cover)
  ≈ 50 EUR per 10 000 EUR round trip ≈ 1/3 of the EUR dev Ø net per trade - price it in stage 6 before the scan
  (or decide on CFD/swap execution and price its financing instead). US: no FTT (SEC fee negligible), tight
  large-cap spreads; the close at ≈ 22:00 CET needs a per-market close for the t+1 fill rule.
- Data/engine: LSE quotes on Yahoo are in GBp (pence) and dividends may arrive in another unit → a 100× error
  breaks the exact total-return factor (unit + currency per ticker in the manifest, plausibility check); union
  calendar TARGET/UK/US with MtM carried over local holidays; survivorship (US utilities saw many mergers and
  take-privates 2014-2026; today's constituents only, §5).
- Pro: attacks the constraint G5 actually measures (breadth) without loosening a test; the holdout stays untouched
  until the extended design passes G4-G6; if B fails in dev, path A remains available on a clean holdout.
  Con: weeks of work (multi-currency D1-D4, FX overlay, per-market costs, tests), more researcher degrees of
  freedom (universe choice); the new groups may be sparse too or fail on costs (UK).

Assessment (not a decision): B first. A spends the single-use holdout on a test that is expected to fail even if
the edge is real and cannot say why; B targets the binding constraint. In either path the Spanish FTT goes into
the cost model first. If A is chosen for speed: A1, FTT included, G5 ❌ recorded, and a DSR fail closes the
EUR-only hypothesis (no re-run on 2020-2026 with other thresholds).

#### Rule change #11 - path B, step 1 (cost model, UK sleeve, candidate availability)
Decision: path B. The holdout stays untouched until the extended design has passed G4-G6 in the inner
walk-forward; path A remains available on a clean holdout if B fails in dev.

What #11 does *not* change: no selection threshold (q 0.25, β (0.4, 2.2), β stability ±45 %, t½ [3, 40],
profit multiple 3, 2 m EUR), entry 2.4, capital base 20 000 EUR, gates. On an EUR-only snapshot every EUR
result is identical: the ES FTT starts 2021-01-14 (0 in every dev fill and every dev-window stage-6 price), the BH
family of an EUR-only universe is the same, and the stage-0 factor of EUR names is 1 (tests: all 105 pre-#11
tests unchanged, `test_adding_a_sleeve_does_not_change_the_eur_bh_family`).

Protocol-relevant choices of #11 (all made before any UK/US data was seen):
- BH per currency sleeve. With one global family, adding the UK/US pairs would change m and thereby the BH
  threshold of the EUR pairs - the six-look EUR sleeve could gain or lose its two core pairs through a universe
  change alone. Separate families keep each sleeve's test identical to v3.1 inside that sleeve; the price is
  that the FDR is controlled per sleeve (≈ q overall for independent sleeves, not guaranteed in general).
- Taxes enter the round-trip cost and are therefore multiplied by 3 in stage 6, like every other cost. A tax is
  certain, so the ×3 margin is conservative; for UK pairs it means target profit ≥ 3·(50 + spread + commission
  + borrow) ≈ 180-210 bps, i.e. σ_eq ≳ 1.9-2.2 % at β = 1 (the stage-6 figure is 1e4·σ_eq·1.9/(1 + β)).
  Execution reality: 50 EUR SDRT per 10 000 EUR round trip is ≈ 1/3 of the EUR dev Ø net per trade (147.73 EUR).
  CFD/swap execution would replace SDRT by financing costs - a separate decision.
- Stage 6 prices the highest rate over the trading year after the window, counting only taxes enacted by the
  window end (Ley 5/2020 was published 2020-10-16, so a refit at 2020-12-31 prices the FTT; one at 2020-06-30
  would not). The engines charge the rate of the actual fill date.

Candidate availability (local run 2026-09-27, `universe_availability --save` on c0e502b, Yahoo via yfinance
1.7.0, 2014-01-01 → 2019-12-31 only; stage-0 metrics only; `data/universe_availability_2026-09-27.json`):

| Sleeve | Checked | Stage 0 ✅ | Stage 0 ❌ |
|---|---|---|---|
| UK sleeve (in the universe since #11) | CNA.L, NG.L, SSE.L | 3/3 - median 36 / 72 / 44 m EUR, coverage 100 %, Yahoo unit GBp as declared | – |
| UK candidates | UU.L, SVT.L, PNN.L, DRX.L | 4/4 - 18 / 16 / 8.5 / 4.5 m EUR | – |
| EUR candidates | VIE.PA, RUI.PA, ANA.MC, PPC.AT, ASC.MI, EBK.DE, MVV1.DE, ECV.DE | 3/8 - VIE.PA 35, ANA.MC 11.5, RUI.PA 6.2 m EUR | PPC.AT 1.19, ASC.MI 0.44, MVV1.DE 0.03 m EUR (liquidity); EBK.DE coverage 82 %, 0.01 m EUR; ECV.DE no Yahoo history (delisted after the KKR takeover - survivorship) |
| US candidates | 29 S&P 500 utilities (NEE … AWK, without CEG/VST) | 29/29 - 25-179 m EUR, coverage ≥ 99.9 % | – |

Reading for G5 (arithmetic, no data on relations):
- The UK sleeve alone cannot close G5: 3 names give at most 3 within-sleeve pairs; even if all 3 were selected
  in every fold, 2 + 3 = 5 pairs × 1.5 trades per pair-year × 3 years = 22.5 < 30 trades. Its SDRT hurdle makes
  fewer than 3 more likely.
- G5 needs ≥ 5 additional pairs per fold. Breadth that could deliver them: the 4 UK candidates (UK sleeve 7 names,
  21 pairs) and/or a US sleeve (29 names, 406 pairs in one group - a larger BH family, so economic subgroups need
  to be fixed first). The 3 eligible EUR candidates would join the EUR sleeve and change its candidate pairs and
  BH family (the sleeve with six looks) and all three carry an FTT (FR: VIE.PA, RUI.PA; ES: ANA.MC) - not
  recommended as the lever.
- Structural breaks to fix in the pre-registration of a US sleeve: PCG (Chapter 11, 01/2019, inside the dev
  window), NI (Columbia Pipeline spin-off 07/2015), EVRG (Yahoo carries Westar's history until the 06/2018
  merger with Great Plains), EXC (Constellation spin-off 02/2022, holdout), D (SCANA 2019, gas transmission sale
  2020), AES/NRG (merchant generators, not regulated). UK: PNN.L (special dividend and share consolidation 2020/21 -
  check the split detection), NG.L (rights issue 06/2024, holdout).

Open before the first scan of any further name (next rule change, #12): (1) choose the sleeve(s) and groups with
the inclusion rule above; (2) stage-0 coverage per sleeve calendar (with a large US sleeve the 50 % quorum
calendar would contain US-only trading days such as Easter Monday, 1 May and 26 December, on which EUR names
count as missing); (3) US close ≈ 22:00 CET (fills are pair-local t+1 closes; the portfolio calendar is the
union); (4) FX overlay: the engines book local returns on EUR notionals, i.e. an FX-hedged book without hedge
cost; (5) IT FTT (0.1 % on-exchange since 2013-03, doubled from 2026) and FR FTT (0.3 % since 2017, 0.4 % since
2025-04-01) - both in force in the dev window, so activating them changes reproductions of runs 1-4 and needs
its own row; until then IT/FR pairs are under-costed (→ done in #14). The hourly live engine (IBE.MC in `TOP_EU_TICKERS`) does
not price the FTT either (outside the daily research path).

Server check for #11 (dev window only, nothing touches the holdout):
1. `git pull` → `docker compose restart bot-dashboard bot-scheduler` → pytest in Docker (expected: 122 passed).
2. Reproduction on the *old* snapshot, without `--save` (the report file is overwritten per run):
   `python3 -m src.backtest.inner_walk_forward --snapshot data/daily/<old snapshot>` must give run 5b exactly
   (N = 9, net +1 329.57 EUR; UK tickers show as "nicht im Snapshot").
3. New D1 snapshot (28 tickers): manifest `quote_currency.reported` = GBp for the `.L` names, no `error` status,
   check flagged dividends of the UK names.
4. D2 `--inner-folds --save` and inner WF `--save` on the new snapshot = the first look at the UK sleeve (run 6);
   EUR deviations from run 5b on the new snapshot are Yahoo revisions, not code (step 2 isolates the code).

Test status of #11: the full suite ran locally for the first time - 122 passed (105 existing unchanged + 17 new
in `tests/test_cost_model_and_universe.py`) on Python 3.12.14 (uv-managed venv outside the repository) with
pandas 3.0.6, numpy 2.5.3, statsmodels 0.15.0, pyarrow 25.0.1, yfinance 1.7.0, polars 1.44.2, duckdb 1.1.0.
The Docker image pins `python:3.12-slim` and resolves `requirements.txt` itself; run the suite there as well.

#### Rule change #12 - path B, step 2 (USD sleeve)
Trigger: inner WF run 6 (server, EUR + UK, #11 defaults, reported): the UK sleeve selects no pair in any fold - with
3 names it has only 3 candidate pairs, and even all three could not have closed G5 (#11 arithmetic: 2 + 3 pairs →
22.5 < 30 trades). The EUR pairs are unchanged (9 trades, net +1 329.57 EUR, win rate 88.9 %). G5 stays ❌; the
binding constraint is still breadth.

What #12 changes (code and this section committed before the first scan of any US name; seen so far for these
names: only the stage-0 metrics of #11 - coverage ≥ 99.9 %, median traded value 73-179 m EUR):
- USD sleeve `US_UTILITY_UNIVERSE`: NEE, SO, DUK, AEP, SRE, D, EXC, XEL, PEG, ED, WEC (the user's choice of liquid
  XLU top holdings, in the order of the 29 US names registered in #11; the other 18 stay `EXTENSION_CANDIDATES`,
  so the availability check still covers the same 44 names). One group `us_utilities`, 55 within-sleeve pairs.
  With 11 names the BH family (m = 55) has the size of the EUR family (≈ 45 tested pairs), so the sub-grouping
  that #11 asked for a 29-name sleeve (406 pairs) is not needed. Business models differ inside the group
  (NextEra Energy Resources, Exelon's merchant generation until 02/2022, PSEG Power, Sempra's LNG infrastructure);
  stage 4 decides, no ex-ante sub-groups. M&A inside the dev window (WEC/Integrys 06/2015, EXC/Pepco 03/2016,
  SO/AGL 07/2016, D/Questar 09/2016, DUK/Piedmont 10/2016, SRE/Oncor 03/2018, D/SCANA and NEE/Gulf Power 01/2019)
  is left to stage 4 as well.
- Stage 2: BH q = 0.25 in three separate families EUR / GBP / USD (mechanism of #11, unchanged).
- Stage 0: coverage against the currency-sleeve calendar (`calendar_family="currency"`, §4a) - the stage-0
  analogue of per-sleeve BH: adding or removing a sleeve can change neither the BH threshold nor the stage-0
  verdict of another sleeve (tests: `test_usd_sleeve_leaves_eur_and_gbp_rows_unchanged`,
  `test_stage0_coverage_uses_the_currency_sleeve_calendar`; mutation-checked - reverting either default to
  `"global"` fails them).
- Fetcher: missing days against the sleeve calendar; Yahoo quote unit USD checked like GBp for the UK names.
- Reports: per-sleeve tables in `scanner_diagnostics` (pairs per fold, simulated N - count only) and in
  `inner_walk_forward` (pairs per fold, trades, net PnL, win rate).

What #12 does not change: any threshold of v3.1, entry 2.4 / exit 0.5 / stop 3.8, capital base 20 000 EUR,
portfolio limits (max 3 pairs, max 2 per ticker), gates G4-G6, cost model (no US purchase tax), DSR trial log
(N = 4). On an EUR-only snapshot every result is identical (single currency: both calendar families coincide -
test). On the EUR + UK snapshot of run 6 the EUR calendar can differ only on days on which ≥ 50 % of all 28 names
but < 50 % of the 25 EUR names printed (partial European closures such as 24 December, when the 3 UK names tip the
quorum); `DAILY_RESEARCH_UNIVERSE_11` + `INNER_WF_RUN6_RULES` reproduce run 6 exactly.

Known biases and caveats (recorded before the scan):
- **Universe chosen by today's index weights - not an ex-ante rule.** Weight in 2026 is the result of 2014-2026
  price performance, i.e. it carries information from the dev folds and the holdout (survivorship / look-ahead in
  the universe choice). For a relative-value book the sign of the bias is not obvious, but one consequence is
  concrete: PCG is not in the list. PG&E's Camp Fire (11/2018) and Chapter 11 (01/2019) is exactly the fat-tail
  event - a single-name jump inside a "defensive" regulated group - that the 3.8σ hard stop must survive, and a
  fold-2018 pair with PCG could have carried it. A liquidity rule on the #11 availability data (median traded value
  2014-2019, stage 0 only) would have ranked PCG (109 m EUR) and PPL (100 m EUR) above SRE, PEG, ED, XEL and WEC
  (73-95 m EUR). The dev folds of the USD sleeve therefore understate tail risk. An ex-ante variant (e.g. the 11
  largest candidates by traded value known at the first refit) would be a separate rule change and another look.
- First look: for the 11 US names the diagnostics below and the next inner WF are a first look (v3.1 was tuned on
  EUR folds only). The EUR sleeve keeps its history: run 7 is the eighth look at EUR 2017-2019.
- FDR: q = 0.25 per family; the expected false-discovery share is controlled per sleeve, ≈ q overall only for
  independent sleeves (utility sleeves share the rate factor, so not guaranteed).
- Timing: every pair trades on its own exchange calendar - signal at the local close t, fill at the pair's next
  local close (US close ≈ 22:00 CET). The portfolio book runs on the union of all pairs' trading days and marks a
  pair whose market is closed at its last close (test: US-only closure between signal and fill). Entry candidates
  of one date are ranked after the US close, before any fill they trigger, so the |Z| ranking across sleeves is
  causal. Exits are processed before entries on the same date: a US exit filled at 22:00 CET frees its slot for an
  EUR entry filled at 17:30 CET on that date → up to 4.5 h with 4 open pairs (not corrected, one close at most).
- FX: the engines book local USD returns on EUR notionals = an FX-hedged book without hedge cost. The net USD
  exposure of a pair is G·|1 − β|/(1 + β) plus its PnL (25 % of gross at β = 0.6); at the 2-3 % p.a. USD-EUR rate
  differential of 2017-2019 and 30 days' holding the hedge costs or earns (sign by direction) ≲ 5 EUR per
  10 000 EUR round trip. FX overlay still open for the holdout (#11, item 4).
- Costs: no US transfer tax; SEC Section 31 / FINRA TAF fees on sales ≈ 0.2 bps (< 0.5 EUR per round trip) not
  modelled. The Corwin-Schultz spread from daily ranges overstates the quoted spread of US large caps (typically
  a few bps); commission 4 × 2.50 EUR and borrow 50 bps p.a. are conservative for these names.
- Sharpe annualisation: `annualized_sharpe` uses 252 periods; a book with EUR and US pairs runs on the union
  calendar (≈ 260 days a year), so its G4 Sharpe is understated by ≈ 1 − √(252/260) ≈ 1.5 % (conservative).
- Holdout data (not dev; fix before any holdout run): EXC spun off Constellation (CEG) on 2022-02-01 - the fetcher
  adjusts splits and dividends, not spin-offs, so EXC's series shows the spin-off as a price drop (outlier flag,
  and a hard stop for any EXC pair open then); NEE 4:1 split 10/2020 (split detection - check the manifest
  action); D sold its gas transmission business and cut its dividend in 2020.
  *Corrected by the D1 run below:* Yahoo books the CEG spin-off as a 1.402 "split" on 2022-02-02 and delivers
  EXC's history already adjusted - no artificial drop.

G5 arithmetic for #12 (data-free; 1.5 trades per pair-year, holdout 6.74 years): G5 needs 30 / (3 · 1.5) = 6.67,
i.e. 7 pairs in every fold. With 2 EUR and 0 UK pairs per fold the USD sleeve must deliver ≥ 5 pairs per fold
(stage 7 caps it at 11 = 11 names × 2 / 2) or trade faster; at q = 0.25 on m = 55 that means ≥ 5 stage-2
discoveries per fold that also pass stages 3-6. A larger BH family does not guarantee more discoveries.

Open decision before run 7 (recommended, not decided): a stopping rule for the dev window (research plan, open
item 5). Proposal: if the inner WF on EUR + UK + US (run 7) fails any of G4-G6, no further threshold or universe
change is tried on 2017-2019; the next step is then either path A on the untouched holdout (EUR anchor, knowingly
underpowered) or closing the daily hypothesis.

Server check for #12 (dev window only, nothing touches the holdout):
1. `git pull` → `docker compose restart bot-dashboard bot-scheduler` → pytest in Docker (expected: 134 passed).
2. Code reproduction of run 6 on the run-6 snapshot, nothing saved (expected output `9 1329.57`):
   ```bash
   docker compose --profile research run --rm -T bot-research python3 - <<'EOF'
   from pathlib import Path
   from src.backtest.inner_walk_forward import INNER_WF_RUN6_RULES, run_inner_walk_forward
   from src.data.daily_fetcher import load_snapshot
   from src.data.daily_universe import DAILY_RESEARCH_UNIVERSE_11
   snapshot = load_snapshot(Path("data/daily/<run-6 snapshot>"))
   r = run_inner_walk_forward(snapshot, universe=DAILY_RESEARCH_UNIVERSE_11, rules=INNER_WF_RUN6_RULES)
   print(r.metrics["n_trades"], round(r.metrics["net_pnl_eur"], 2))
   EOF
   ```
3. New D1 snapshot (39 tickers): manifest `quote_currency.reported` = USD for the 11 US names, no `error`,
   `calendar.per_sleeve` with EUR / GBP / USD, missing days of the US names ≈ 0 %; NEE split action, EXC 2022
   outlier and flagged dividends reviewed.
4. `python3 -m src.analysis.scanner_diagnostics --spec v3.1 --targets 5 7 9 11 --simulate --verify --save`
   (count-only N; compare with the local result below - differences are Yahoo revisions, not code).
5. D2 `--inner-folds --save` and inner WF `--save` on the new snapshot = run 7 (first PnL look at the USD sleeve).

Test status of #12: 134 passed (122 existing unchanged + 12 new in `tests/test_usd_sleeve.py`) on Python 3.12.14
(uv venv outside the repository) with pandas 3.0.6, numpy 2.5.3, statsmodels 0.15.0, pyarrow 25.0.1,
yfinance 1.7.0, polars 1.44.2, duckdb 1.1.0.

**Results of #12 - local run on b5d23a8 (2026-09-27, dev window only; diagnostics count only, no PnL/Sharpe
looked at; the server run is binding):**
- D1 snapshot `data/daily/2026-09-27` (local, fingerprint 581badda1f33b9ab): 39/39 tickers, status 5 ok / 34 warn /
  0 error; Yahoo unit USD for all 11 US names; sleeve calendars EUR 3 242 / GBP 3 217 / USD 3 202 days
  (2014-01-02 → 2026-09-25); missing days of the US names 0.00 % (XEL 0.03 %) against the USD calendar. Splits:
  NEE 4:1 (2020-10-27) and SRE 2:1 (2023-08-22) `already_adjusted`; EXC: the CEG spin-off appears as a 1.402 split on
  2022-02-02, history already adjusted by Yahoo (log jump +3.8 %, `already_adjusted`, no outlier) - EXC's series is
  continuous, its pre-2022 part carries the CEG shares as if reinvested in EXC (a holdout-only effect; the annual
  refit and stage 4 see it). Aside for the UK sleeve (no USD impact): the Yahoo Adj-Close cross-check deviates by
  41-51 % on CNA.L/NG.L/SSE.L while no dividend is flagged (per-event yields inside 0.1-15 %) - Yahoo's Adj Close of
  the `.L` names is apparently not dividend-adjusted; our total-return factor is plausible. Recheck on the server.
- Stage 0 (all three folds): EUR 18-19/25, GBP 3/3, USD 11/11 eligible; tested pairs m = EUR 73-85, GBP 3, USD 55.
- Isolation on real data: the fold-2018 EUR selection is identical for the 39-name universe with the sleeve
  calendar, the 39-name universe with the universe calendar, the run-6 universe (28 names, universe calendar) and
  the EUR sleeve alone (18 eligible, m = 73, same BH p for every EUR pair).
- `scanner_diagnostics --spec v3.1 --targets 5 7 9 11 --simulate --verify --save` (verification exact):

| Fold | EUR | GBP | USD (BH p) | total |
|---|---|---|---|---|
| 2017 | EDP.LS/NTGY.MC, RED.MC/ENG.MC | – | AEP/ED 0.103, XEL/ED 0.156, AEP/XEL 0.244, DUK/D 0.244 | 6 |
| 2018 | EDP.LS/NTGY.MC | – | NEE/D 0.050, AEP/ED 0.074, AEP/XEL 0.143, D/ED 0.143, DUK/SRE 0.143, SRE/EXC 0.217 | 7 |
| 2019 | EDP.LS/NTGY.MC, RED.MC/ENG.MC | – | AEP/XEL 0.103 | 3 |

  USD stage verdicts per fold: 2017 - 27 × stage 1, 11 × stage 2, 2 × stage 3, 10 × stage 4, 1 × stage 7, 4 selected;
  2018 - 33 / 9 / 0 / 0 / 7 (ticker limit) / 6; 2019 - 38 × stage 1, 16 × stage 2, 1 selected. Half-lives of the
  selected USD pairs 14.7-30.9 days.
- **Simulated trade count, inner WF 2017-2019 at entry 2.4 (count only): N = 32** (EUR 9, GBP 0, USD 23) on 16
  pair-years = 2.00 trades per pair-year, 10.67 per year → projected holdout trades 71.8 (6.73 years). Per pair:
  RED.MC/ENG.MC 6, AEP/ED 5, AEP/XEL 4, DUK/SRE 4, ED/XEL 4, EDP.LS/NTGY.MC 3, NEE/D 2, EXC/SRE 2, D/DUK 1, D/ED 1.
  35 entry-signal days, 3 blocked by the 3-pair cap, 0 by the ticker limit. The count includes the forced
  END_OF_DATA liquidation on 2019-12-31, as in every inner WF.
- #10 grid: every candidate variant (t½ ≤ 60 d, β (0.3, 2.5), multiple 2.5 / 2.0, combinations) is inert again -
  identical pair sets, N = 32. Control q 0.35 re-admits EDP.LS/ENEL.MI (fold 2017, BH p 0.2595); the train-only
  screen flags it `toxisch` (hard-stop share 50 %) - the screen recognises the one pair known to be toxic.
- EUR on this local snapshot: RED.MC/ENG.MC misses fold 2018 at stage 2 (BH p 0.352; run 5b on the server snapshot:
  selected in every fold) - independent of #12 (same result EUR-only, see isolation), i.e. Yahoo revisions between
  the two snapshots move a core pair across the BH threshold. EUR N stays 9.

Reading (no rule change chosen from this output):
- **G5 count criterion met in the dev folds - with a margin of 2 trades** (32 ≥ 30; 71.8 ≥ 50). The USD sleeve
  delivers 23 of 32 trades, and its pairs trade faster than the EUR pairs (≈ 2.1 vs. 1.8 per pair-year).
- Fragile breadth: only AEP/XEL is selected in all three folds; fold 2019 has 1 USD pair (38 of 55 pairs fail
  EG at the raw level). The holdout projection assumes the 2017-2019 rate of 10.7 trades a year; with the 2019
  fold's 3 pairs the rate would be ≈ 6 a year (≈ 40 holdout trades, G5b ❌).
- Weak discoveries: the selected USD pairs have BH p 0.05-0.24 against q = 0.25 - up to a quarter of them may be
  false discoveries in expectation. Concentration: 6 of the 8 distinct USD pairs (11 pair-years) share AEP, ED, XEL
  or D; their trades are correlated, so N overstates the independent evidence.
- Counts say nothing about G4/G6: the first PnL look at the USD sleeve is inner WF run 7 on the server
  (`inner_walk_forward --save` on the server's new snapshot). Its N can differ from 32 by Yahoo revisions.
  Universe-choice bias (2026 weights, no PCG) applies to every run-7 number.

#### Rule change #13 - path A after inner WF run 7 (holdout trial prepared, not run)
Result of run 7 (server, #12 defaults on the 39-name snapshot, reported):

| Sleeve | Trades | Net PnL | Ø net / trade | Win rate |
|---|---|---|---|---|
| EUR (EDP.LS/NTGY.MC, ENG.MC/RED.MC) | 9 | **+1 329.57 EUR** | +147.73 EUR | 88.9 % (8/9) |
| USD (11 US utilities) | 23 | **−646.07 EUR** | −28.09 EUR | 39.1 % (9/23) |
| GBP | 0 | – | – | – |
| Portfolio | 32 | +683.50 EUR (+3.42 % on 20 000 EUR, 3 years) | +21.36 EUR | 53.1 % (17/32) |

Portfolio Sharpe 0.28 → G4 ❌ (> 0.8 needed). The USD sleeve closed the count gap of G5 (32 ≥ 30) and moved the failure
from breadth (G5) to quality (G4). The EUR rows equal runs 5b/6 to the cent - the per-sleeve BH family and stage-0
calendar of #11/#12 kept the EUR selection isolated, as designed.

Decision (stopping rule proposed in #12 before run 7, applied now): no further threshold or universe change on
2017-2019. Path B is abandoned; the single-use holdout is evaluated once on path A, variant A1 (pre-registered in #11).

Reading (senior-quant view, recorded before any holdout contact):
- The USD sleeve was the only first-look test of the frozen spec v3.1 (v3.1 was shaped on the EUR folds over eight
  looks). On names it had not been tuned on, it selected pairs (BH p 0.05-0.24) that lost after costs: −28.09 EUR
  per trade, 39.1 % winners. That is evidence against the selection method itself, not only against US utilities;
  the EUR +1 329.57 EUR rests on two Iberian pairs, 9 trades and the eighth look at the same window. The prior for
  path A is lower after run 7 than before it.
- Dropping the USD sleeve after its loss adds no degree of freedom: path A ("EUR universe as is", A1) was defined in
  #11 and the stopping rule in #12, both before run 7, and the EUR sleeve is the universe of runs 1-5b. What it
  cannot undo: the EUR dev result is known and was tuned on. The holdout is the first clean test.
- Power (unchanged since #11): ≈ 20 expected trades; even at the optimistic dev Sharpe 0.85-0.90,
  P(holdout Sharpe ≥ 1.09) ≈ 30-34 %. G5 is recorded ❌ (knowingly underpowered), not waived. A DSR fail cannot
  separate "no edge" from "too few trades" - by pre-registration it closes the EUR-only daily hypothesis anyway.
- Fragile anchor: on the local snapshot (581badda1f33b9ab) RED.MC/ENG.MC misses fold 2018 at stage 2 (BH p 0.352);
  its selection sits near the BH threshold and moves with Yahoo revisions. A1 refits every year and may lose it.

What #13 changes (code 2534886):
- `DAILY_RESEARCH_UNIVERSE = EU_UTILITY_UNIVERSE` (25 names). UK/US sleeves stay defined but inactive:
  `DAILY_RESEARCH_UNIVERSE_12` (EUR + UK + US, run 7 with default rules), `DAILY_RESEARCH_UNIVERSE_11` (+ `INNER_WF_RUN6_RULES`,
  run 6), `SLEEVES` registry, `ACTIVE_SLEEVES = ("EUR",)`. `REGISTERED_MEMBERS` (#12 universe + candidates) feeds the
  fetcher's quote-unit and sleeve-calendar check, so a 39-name snapshot stays verifiable. Fetcher default: 25 tickers.
- `HoldoutUnlock(until, trial)` in `daily_scanner`: `validate_window` / `window_data` / `scan_window` accept it and
  then allow windows up to `until`; without it everything stays locked at DEV_END (the scanner CLI never unlocks).
- `src/backtest/holdout_trial.py` - the trial (below).

What #13 does not change: any v3.1 threshold, entry 2.4 / exit 0.5 / stop 3.8, time stop 2·t½, frozen exit frame,
capital base 20 000 EUR, portfolio limits (3 pairs, 2 per ticker), cost model (ES FTT, UK SDRT; IT/FR still open),
gates, DSR criterion, trial log (N = 4). On any snapshot the EUR-only default reproduces the EUR sleeve of runs 6/7
exactly (per-sleeve BH family and stage-0 calendar); on the server snapshots of 5b-7 that is 9 trades, +1 329.57 EUR.
Tests: 143 passed (134 existing, 4 of them switched to the `DAILY_RESEARCH_UNIVERSE_12` constant; 9 new in
`tests/test_holdout_trial.py`, synthetic data only - no test reads a real snapshot).
Mutation-checked: an unbounded unlock, printing before registration and a disabled trial-count check each fail a test.

**Holdout trial A1 (`src/backtest/holdout_trial.py`) - specification as pre-registered:**
- Universe `HOLDOUT_UNIVERSE` = `EU_UTILITY_UNIVERSE` (pinned, independent of later defaults), within-group, spec v3.1.
- Annual refit at year-end 2019 … 2025 on the expanding window 2014-01-01 → (Y−1)-12-31; trading year Y =
  2020 … 2026 (2026 until the snapshot's last date). Entries of fold Y only in Y; open positions run with their own
  model until exit; END_OF_DATA liquidation on the last date. Engine/portfolio = inner WF (`INNER_WF_ENGINE`, 20 000 EUR,
  max 3 pairs by |Z|, max 2 per ticker, t+1 close fills, full cost matrix incl. ES FTT from 2021-01-14 and, since
  #14, IT/FR FTT; stage 6 of every refit prices the taxes enacted by its window end).
- Binding criterion: DSR ≥ 95 % on the net daily MtM returns, N = entries in `data/dsr_trial_log.json` incl. this
  trial (pre-registered 4 + 1 = 5), V[SR_n] = 1/(T−1) (the logged hourly trials ran on other data, their dispersion
  is not used). Hurdle at T = 1 700: Sharpe ≥ 1.09 (`required_sharpe` reproduces it; test). Informative: G5 ≥ 50
  holdout trades, G6 MaxDD < 15 %, PSR (N = 1), trades with an IT/FR leg.
- Fail-safes: without `--confirm-trial` only the pre-flight runs (exit 6) - snapshot integrity, all 25 tickers
  present, holdout ≥ 1 year, spec/engine frozen, trial-log count = `--expected-prior-trials` (default 4), holdout not
  consumed; it reads snapshot metadata only, never a holdout price (test: price accessors raise). Single use: a logged
  entry with `metrics.protocol = "daily-holdout-A1-eur-anchor"` or an existing `holdout_trial_A1.json` blocks every
  further run (exit 8). Order: simulate → `register_trial` → save report → print; if registration fails, nothing is
  shown (exit 5). Exit codes: 0 DSR ≥ 95 % · 1 DSR < 95 % · 3 snapshot · 4 spec · 5 trial log · 6 pre-flight only ·
  7 trial count ≠ expected · 8 consumed.
- Local pre-flight on the local snapshot 2026-09-27 (metadata only): window 2020-01-01 → 2026-09-25 (6.73 years,
  T ≈ 1 697, hurdle 1.09), refits 2019 … 2025, 25/25 tickers present - and **refused with exit 7**: the repository
  copy of the trial log holds 2 entries, not the 4 registered on the server. The trial can only run on the server.

Open before `--confirm-trial` (decide, then run exactly once):
1. **IT/FR FTT** (research plan, open item 4: "own row before the holdout"). A1 refits on the whole EUR sleeve; 10 of
   its 25 names are Italian or French (ENGI.PA, ENEL.MI, A2A.MI, IRE.MI, ACE.MI, HER.MI, TRN.MI, SRG.MI, IG.MI,
   ERG.MI). v3.1 never selected such a pair in the dev folds, but a holdout refit may, and its trades would be
   under-costed (IT 0.1 % on purchases, doubled from 2026; FR 0.3 %, 0.4 % since 2025-04-01 - ≈ 10-30 EUR per
   10 000 EUR round trip vs. the dev Ø net of 147.73 EUR). Options: (a) model both date-exactly as rule change #14
   before the trial (recommended; in the dev window it changes only reproductions with IT/FR pairs, i.e.
   EDP.LS/ENEL.MI in run 4); (b) accept the gap and read `trades_with_unmodelled_ftt_leg` in the report. The
   pre-flight prints the gap as a warning and does not block.
   **→ Decided (a), implemented as rule change #14 (0d157e2) - see below.**
2. **Snapshot:** use the server snapshot of run 7 (contains all 25 EUR names; the dev EUR result is known on it)
   rather than a new download - a new Yahoo vintage can move RED.MC/ENG.MC across the BH threshold (local vs.
   server). Reproduce first (dev window only, nothing saved): EUR-only default → `9 1329.57`.
3. **Trial log:** run where `data/dsr_trial_log.json` holds the 4 registered trials (server); do not commit a log
   with fewer entries over it.

Server procedure: superseded by rule change #14 below (same three steps; pytest 185 passed, step 1 also checks
that the #11 and #14 cost registries give identical dev trades).

#### Rule change #14 - final cost lock before the holdout (IT/FR FTT)
Trigger: open item 1 before `--confirm-trial` (#13; research plan, open item 4). Decision: option (a) - model the Italian
and French FTT date-exactly before the trial. Fixed before any holdout contact; no dev PnL was looked at for it (the
local check below prints counts and identities only). Code 0d157e2.

| Tax | Scope | Rate by settlement date | Legal basis (enacted) | Last trade date at the old rate (T+2) |
|---|---|---|---|---|
| IT FTT | every `.MI` purchase (Italian issuers), on-exchange rate | 0.12 % 2013 · 0.1 % 2014-01-01 → 2025-12-31 · **0.2 % from 2026-01-01** | L. 228/2012 art. 1 c. 491-500 (GU 2012-12-29) · L. 199/2025 = Legge di bilancio 2026, art. 1 c. 28-30 (GU 2025-12-30; OTC 0.2 → 0.4 %) | 2025-12-29 |
| FR FTT | every `.PA` purchase (French issuers > 1 bn EUR) | 0.2 % 2012-08-01 → 2016-12-31 · 0.3 % 2017-01-01 → 2025-03-31 · **0.4 % from 2025-04-01** | art. 235 ter ZD CGI · LF 2017, loi 2016-1917 (JO 2016-12-30) · LF 2025, loi 2025-127 art. 98 (JO 2025-02-15) | 2016-12-28 · 2025-03-27 |

**Deviations from the task specification (flagged - decide before `--confirm-trial`):**
- IT: the task said 0.10 % "for the whole period". The Legge di bilancio 2026 doubled the on-exchange rate to 0.2 % for
  transfers settled from 2026-01-01, so the date-exact model charges 0.2 % on `.MI` purchases in the ≈ 9 months of 2026
  in the holdout, and the refit at 2025-12-31 prices it in stage 6. The literal spec (0.1 % throughout) would
  under-cost those purchases by 10 bps per leg; it is one edit (drop `IT_FTT_2026` and the `until` of `IT_FTT`).
- FR: the task said 0.30 % until 2025-03-31. Before 2017 the rate was 0.2 %; only train-window simulations touch it
  (IS reference, the toxicity screen of diagnostics #10). Every trading fill of the dev folds 2017-2019 pays 0.3 %.
- Dating: both taxes accrue at settlement (IT: data di regolamento; FR: règlement-livraison, BOFiP BOI-TCA-FIN-10-30
  §50), as the ES FTT of #11. The calendar dates above are settlement dates; with T+2 the 0.4 % applies from trade date
  2025-03-28 (Friday), the 0.2 % IT rate from trade date 2025-12-30. Stage 6 counts IT 2026 from the refit at
  2025-12-31 (law published 2025-12-30) and FR 0.4 % from the refit at 2025-12-31 (the 2024-12-31 refit did not know it).

Mechanics:
- Stage 6: tax bps = 1e4·(r_dep + β·r_hedge)/(1 + β) at the highest rate over (window end, +366 d] among the laws enacted
  by the window end. New `TransactionTaxRule.until_announced`: a rate step's end counts only once its successor is
  enacted, so the old rate never drops out of a horizon early (without it a window ending 2025-12-29 would have priced
  `.MI` at 0 for 2026: the end of the 0.1 % rule was known, the 0.2 % rule not yet).
- Engines: the long leg at the entry fill and the short cover at the exit fill, each at the rate of its own settlement
  date (a FR pair opened on 2025-03-26 and covered on 2025-04-01 pays 0.3 % at entry and 0.4 % at the cover - test).
- Registries: `DEFAULT_TAX_MODEL` (#14) · `TAX_MODEL_11` (ES FTT, UK SDRT = #11-#13) · `NO_TAX_MODEL`.
  `INNER_WF_RUN4_ENGINE` / `INNER_WF_RUN5_ENGINE` are pinned to `TAX_MODEL_11` (run 4 traded EDP.LS/ENEL.MI);
  `INNER_WF_ENGINE_11` is the engine of runs 5b-7; runs 1/2 need `EngineConfig(z_entry=2.4 / 2.0, tax_model=TAX_MODEL_11)`.
- Holdout trial: `HOLDOUT_ENGINE` (= `INNER_WF_ENGINE`) prices ES/IT/FR FTT. `unmodelled_ftt_tickers` now derives the gap
  from the engine's tax model (members of a purchase-tax country ES/FR/GB/IT that no rule covers) - empty for the
  25-name EUR sleeve, so the pre-flight warning is gone; the pre-flight prints the rate schedule ("Kaufsteuern (#14 …)");
  the report keeps `trades_with_unmodelled_ftt_leg` (expected 0) and adds `trades_with_it_fr_leg` (the informative count
  pre-registered in #13).
- Economics per 10 000 EUR gross round trip: both legs `.MI` ≈ 10 EUR (2026: ≈ 20 EUR); ENGI.PA/ENEL.MI at β 0.8 ≈ 21 EUR
  (2026: ≈ 31 EUR) - vs. the dev Ø net of 147.73 EUR per trade. Stage 6 multiplies costs by 3: an IT/IT pair needs 30 bps
  (after the 2025-12-31 refit 60 bps) more target profit, a FR/FR pair 90 bps (120 bps).

What #14 does not change: any v3.1 threshold, entry 2.4 / exit 0.5 / stop 3.8, time stop, exit frame, capital base
20 000 EUR, portfolio limits, universe (EUR sleeve, 25 names), gates, DSR criterion, trial log (N = 4, no trial run).
`SCANNER_SPEC_VERSION` carries "#14: IT/FR FTT in stage 6" (label only, `frozen_spec` unaffected).

Dev window 2017-2019 - verification:
- By construction: #14 touches only `.MI`/`.PA` names; for every other registered name the #14 and #11 registries give
  the same rate on every date 2014-2026 (test). The Iberian core pairs of runs 5b-7 (EDP.LS/NTGY.MC, ENG.MC/RED.MC) have
  no such leg.
- Local check (snapshot 581badda1f33b9ab, EUR default, dev window only, nothing saved, no PnL printed): inner WF with
  `INNER_WF_ENGINE` (#14) vs. `INNER_WF_ENGINE_11` (#11): **N = 9 under both, trade frames and daily equity
  bit-identical**, transaction tax 0, no trade with an IT/FR leg; selected pairs per fold identical (2017 both core pairs,
  2018 EDP.LS/NTGY.MC only - the known local Yahoo vintage, 2019 both). Stage verdicts of all 73 / 73 / 85 pairs of the
  refits 2016 / 2017 / 2018 identical under both registries; every IT/FR pair fails at stage 1-4 (EG, BH, β band,
  β stability) before stage 6 could bind.
- Binding: the server reproduction on the run-7 snapshot must still print `9 1329.57` (step 1 below).

Reproductions affected: anything with an IT/FR leg under the default registry (run 4: use the pinned engines).
Diagnostics #10 (`scanner_diagnostics`, default engine `INNER_WF_ENGINE`): count-only N unchanged (taxes change no signal
or fill); the train-only toxicity screen now charges IT/FR FTT on its 2014-2016 fills (the control pair EDP.LS/ENEL.MI was
flagged on its hard-stop share, not on PnL). Scanner JSON reports list `tax_rules` = ES_FTT, FR_FTT, IT_FTT, UK_SDRT.

Not modelled (residual, see §5): market-cap exemptions, intraday netting, OTC rates, Belgian TOB, FTT in the hourly
live engine.

Protocol reading: a cost-only change fixed in #13 as option (a) before any holdout contact. It can only lower the net of
IT/FR trades, i.e. it makes the holdout test harder, never easier; no dev result it could have been tuned on changes.

Test status of #14: 185 passed (143 existing, 6 of them adapted - registry coverage and `tax_rules` in
test_cost_model_and_universe, default universe / pre-flight / end-to-end in test_holdout_trial, run-5 engine in
test_inner_walk_forward; 42 new in `tests/test_it_fr_ftt.py`, synthetic data only) on Python 3.12.14 (uv venv outside
the repository) with pandas 3.0.6, numpy 2.5.3, statsmodels 0.15.0, pyarrow 25.0.1. Mutation-checked: registry without
IT/FR (39 fail), step ends known before the successor is enacted (3 fail), FR dated by trade instead of settlement (2 fail).

Server procedure (after `git push origin refactor/decay-stop-risk-engine` from the Mac; replaces the #13 procedure):
```bash
git pull && docker compose restart bot-dashboard bot-scheduler
docker compose --profile research run --rm bot-research python3 -m pytest -q        # expected: 185 passed
# 1) reproduction on the run-7 snapshot - dev window only, nothing saved
#    expected output:  9 1329.57
#                      9 1329.57 True     (#11 registry, trade frames identical)
docker compose --profile research run --rm -T bot-research python3 - <<'EOF'
from pathlib import Path
from src.backtest.inner_walk_forward import INNER_WF_CAPITAL_EUR, INNER_WF_ENGINE_11, run_inner_walk_forward
from src.data.daily_fetcher import load_snapshot
from src.portfolio.portfolio_engine import PortfolioConfig
snapshot = load_snapshot(Path("data/daily/<run-7 snapshot>"))
r = run_inner_walk_forward(snapshot, include_is_reference=False)
r11 = run_inner_walk_forward(snapshot, include_is_reference=False,
                             portfolio=PortfolioConfig(initial_capital_eur=INNER_WF_CAPITAL_EUR, engine=INNER_WF_ENGINE_11))
print(r.metrics["n_trades"], round(r.metrics["net_pnl_eur"], 2))
print(r11.metrics["n_trades"], round(r11.metrics["net_pnl_eur"], 2), r.portfolio.trades.equals(r11.portfolio.trades))
EOF
# 2) pre-flight - metadata only (expected: "Pre-flight bestanden", exit code 6, no FTT warning, "Kaufsteuern (#14 …)")
docker compose --profile research run --rm bot-research \
    python3 -m src.backtest.holdout_trial --snapshot data/daily/<run-7 snapshot>
# 3) THE holdout trial 2020-2026 - exactly once; registers N = 5, prints the result only after registration
docker compose --profile research run --rm bot-research \
    python3 -m src.backtest.holdout_trial --snapshot data/daily/<run-7 snapshot> --confirm-trial
```
After step 3: commit the server's `data/dsr_trial_log.json` (N = 5) and archive `holdout_trial_A1.json`; a DSR fail
closes the EUR-only daily hypothesis - no second run on 2020-2026 with other settings.

#### Holdout trial A1 - result and closure of the daily hypothesis (2026-09-27)
Run: `holdout_trial --confirm-trial` on the server, run-7 snapshot, code = the pushed branch head 7909ff8 (#14 cost
model; the exact commit is recorded in the trial-log entry). Registered as trial N = 5 before the result was shown.
Reported result:

| | Holdout A1, 2020-01-01 → snapshot end (≈ 6.7 years) | Dev reference, run 5b (2017-2019) | Pre-registered expectation / criterion |
|---|---|---|---|
| Trades | **7** (≈ 1.0 per year) | 9 (3.0 per year) | ≈ 20 (1.5 × 2 pairs × 6.74 years); G5 ≥ 50 (informative) → ❌ |
| Net PnL | **−125.22 EUR** (−0.63 % on 20 000 EUR) | +1 329.57 EUR (+6.65 %) | – |
| Ø net per trade | −17.89 EUR | +147.73 EUR | – |
| Sharpe (annualised, net daily MtM) | **−0.06** | ≈ 0.85-0.90 | ≈ 1.09 needed for DSR ≥ 95 % (N = 5, T ≈ 1 700) |
| DSR (N = 5) | **9.0 %** | – | ≥ 95 % → **❌ FAIL (binding)** |
| Pairs | EDP.LS/NTGY.MC selected in no refit 2019-2025; ENG.MC/RED.MC lost after costs (ES FTT from 2021) and regime shifts | both core pairs in every fold | annual refit, a core pair may drop out (#11) |

Not transcribed here (in `holdout_trial_A1.json` on the server): pair lists per year, cost breakdown, MaxDD, PSR,
exit reasons, `trades_with_it_fr_leg`. Consistency check with the repository's DSR code (normal moments): Sharpe −0.06
at N = 5, T ≈ 1 697 gives z ≈ −1.35, DSR ≈ 8.9 % (reported 9.0 % with the realised skew/kurtosis); the undeflated
PSR (N = 1) is ≈ 44 % - the trial would fail without any multiple-testing correction.

Verdict: FAIL on the binding, pre-registered criterion. By pre-registration (#11 "Holdout paths", #13) the EUR-only
daily hypothesis is **closed**: no second run on 2020-2026 with other settings, thresholds, universe or costs.

Reading (senior-quant view):
- Falsified, not merely underpowered: the pre-registered caveat was that a fail on ≈ 20 trades could not separate "no
  edge" from "too few trades". The outcome is not a positive-but-insignificant estimate - the point estimate is
  negative (Sharpe −0.06, −17.89 EUR per trade). The dev edge did not transfer.
- Selection-level failure: the anchor pair EDP.LS/NTGY.MC (≈ 60 % of the dev net PnL) passed the frozen scanner in no
  holdout year - as reported, this includes the fold 2020, whose refit window 2014-2019 contains no holdout data. One
  more dev year (2019) in the expanding window was enough to drop it: the selection was fragile already in-sample, and
  the relation the dev folds traded did not persist. The risks recorded before the trial materialised: one Iberian
  regime (#10: IFM/Naturgy 2021, Iberian gas cap 2022-23, Spanish energy levy 2023-24) and the fragile BH position of
  ENG.MC/RED.MC (#13).
- Costs set the sign, not the verdict: the ES FTT costs ≈ 20 EUR per ENG.MC/RED.MC round trip at 10 000 EUR gross (both
  legs Spanish, 0.2 % of the gross). Even if all 7 trades paid it, refunding it (≤ ≈ 140 EUR) would leave the book
  ≈ flat (Sharpe ≈ 0), far from the 1.09 hurdle. Execution reality as feared: a dev edge of ≈ 150 EUR per trade shrank
  below the real round-trip cost.
- Breadth got worse out of sample (≈ 1.0 trades per year vs. 3.0 in dev): G5 and G4 both failed, as in the dev history.
- Both out-of-sample tests of the frozen selection method agree: the USD sleeve in run 7 (−646.07 EUR) and this holdout.
  The negative evidence concerns the method (Engle-Granger + BH on expanding daily windows, annual refit), not only the
  two Iberian pairs.

Closure - what changes:
- **Daily research path (D1-D4, scanner v3.1, holdout A1): CLOSED on 2026-09-27.** No further threshold, universe, cost
  or engine variant is evaluated on 2014-2026 under this hypothesis; the daily path never traded live and gets no live
  port. Code and tests stay for reproducibility (dev runs, diagnostics, the trial itself).
- Holdout consumed: 2020-2026 has been seen for all 25 names of the EUR sleeve. `HOLDOUT_CONSUMED` in
  `holdout_trial.py` (752ed9f) refuses every further run on the pinned EUR universe - pre-flight exit 8, `run_holdout`
  raises `HoldoutConsumedError` - independently of the trial log of the machine (the repository copy still holds 2
  entries, and `--expected-prior-trials` could otherwise be bent to it). Test
  `test_consumed_holdout_is_locked_for_the_pinned_universe`, mutation-checked; suite 186 passed.
- Trial log: N = 5 on the server. Open (server): commit the server's `data/dsr_trial_log.json` (N = 5) over the stale
  repository copy (2 entries) and archive `holdout_trial_A1.json`; never commit a log with fewer entries over it. Every
  future trial of any hypothesis counts on from there (next trial N = 6).

### 4e. Outlook - next research branch: intraday (1H / 15M bars)
Hypothesis of the branch (decided 2026-09-27): on 1H / 15M bars a pair completes enough round trips while its relation
holds, before macroeconomic breaks (2022: gas crisis, Iberian price cap, windfall levies) tear the cointegration - the
daily pairs traded 1-3 times a year and were selected on multi-year windows, so the breaks arrived first.
Preconditions, fixed in a new pre-registration before any data contact (rule change #0 of the branch):
1. New protocol: universe, bar size, estimation windows, gates, stopping rule and DSR criterion committed first; the trial
   log continues (next trial N = 6, higher DSR hurdle).
2. No clean historical holdout for these names: 2020-2026 of the EUR sleeve is known (2022 breaks, pair failures, costs),
   so an intraday study on the same names and years is dev work. The binding out-of-sample test must be forward (paper
   trading on live bars from the registration date, fixed length and minimum trade count) or on untouched instruments.
3. Data: yfinance serves intraday history for only ≈ 730 days (1H) and ≈ 60 days (15M) - it cannot cover 2021-2023 and
   thus cannot test the 2022 argument. A multi-year EU intraday source is a prerequisite (else ≈ 2 years of 1H only).
4. Execution reality gets harder, not easier: the round-trip cost does not shrink with the bar size (spread ≈ 30-40 bps
   by Corwin-Schultz/EDGE, 4 × 2.50 EUR commission, FTT on every position held overnight - ES/IT/FR net only intraday
   purchases and sales), while the move captured per trade (≈ 1.9 σ of a faster-reverting spread) shrinks. A stage-6
   hurdle (target ≥ 3 × round-trip cost) at the intraday σ comes before any backtest; EDGE (2024) instead of
   Corwin-Schultz on intraday bars; bar alignment (hh:55 stamps, §5).
5. Breaks as an explicit risk veto (e.g. rolling β stability / CUSUM on the spread) next to the 3.8σ hard stop and the
   decay stop - higher frequency alone does not protect a position that is open when the break arrives.
6. Start from the hourly engine and research path (§3, §4, trials #1-#4); the pre-registration states which of its known
   failure modes (spread vetoes, ratio-spread β-mismatch, bar alignment) are fixed and how.

### 4f. Fundamental data: ENTSO-E day-ahead prices (branch `feature/fundamental-power-signals`)
**Status (2026-09-27): data layer only.** No signal, veto or strategy uses it; no equity series has been compared with
it; `data/dsr_trial_log.json` unchanged. Rebuilt from scratch - `src/legacy_fundamentals/` (quarantine) and the live
`src/data_fetchers/cached_entsoe.py` are neither imported nor changed.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher            # all 10 zones (DOWNLOAD_ZONES)
docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher --zones AT BE FI IT_CSUD IT_SUD  # subset
docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher --verify   # checksums + schema
```
```python
from src.data.entsoe_fetcher import load_power_prices
from src.data.power_zone_mapping import zone_for_ticker
df = load_power_prices(zone_for_ticker("RWE.DE"), "2019-01-01", "2019-12-31 23:00", as_of=decision_time_utc)
```

Storage: `data/fundamental/power_prices/<ZONE>_day_ahead_2014_2026.parquet` (gitignored, reproducible) + `manifest.json`
(versioned: SHA-256 and content hash per file, per-batch raw SHA-256, coverage and quality report, request parameters
without token, library versions). Raw API answers are cached gzip-compressed in `raw/<ZONE>/` (gitignored): reruns and
`--verify` need no token, and the cache pins the ENTSO-E vintage (`--refresh` re-downloads).

Schema (index `timestamp_utc` = hour start, UTC, gap-free hourly grid over the requested delivery days):
`price_eur_mwh` (NaN if missing) · `quality` `ok`/`ffill`/`missing` · `n_mtu`, `resolution_min` (0 unless ok) ·
`zone`, `eic` (EIC in force for that hour) · `delivery_day` (CET/CEST date) · `gate_closure_utc` (D−1 12:00 CET/CEST) ·
`published_by_utc` (D−1 13:00 CET/CEST, DST-aware). `load_power_prices(..., as_of=t)` keeps hours with
`published_by_utc ≤ t` (point-in-time); start/end bounds are inclusive on `timestamp_utc`, naive values are UTC.

Rules:
- Request: A44 with `contract_MarketAgreement.type = A01`, one request per CET calendar year and EIC segment (DE_LU: 14);
  pacing 0.25 s, up to 5 attempts with backoff 2·2^(n−1) s (cap 120 s, `Retry-After` honoured) on timeouts, connection
  errors and HTTP 429/5xx; 401/403 and other 4xx fail immediately; "No matching data" = empty. Token only from
  `ENTSOE_API_KEY`, redacted from every message.
- Parsing: own namespace-agnostic XML parser. Only SDAC prices: classification sequence 1 or untagged; curve type A03
  expanded (omitted position = previous value, nothing before position 1 invented); unit EUR/MWH and `in_Domain` = the
  requested EIC enforced.
- Hourly: mean over **complete** hours only (SDAC resolution preferred: 60 min before delivery day 2025-10-01, 15 min
  from then); an hour with a missing MTU is missing, conflicting duplicate MTUs are missing.
- Gaps: interior NaN runs ≤ 2 h inside one EIC segment are forward-filled (`quality = "ffill"`); longer runs and
  leading/trailing runs stay NaN as a whole. No substitute values of any kind.
- Hard validation on fetch and on every load (`PowerPriceDataError`): gap-free hourly UTC index, flags consistent with
  NaN/MTU columns, fills ≤ 2 h and equal to the last price of the same segment, `eic` = segment register,
  `delivery_day`/`gate_closure_utc`/`published_by_utc` = schedule, lead from publication to delivery within 11-35 h, no
  price retrieved before its auction was published. Soft report: missing days, price bounds [−500, 4000] (warning only),
  stale runs ≥ 24 h, 23/25-hour days, periods not spanning one delivery day, dropped sequences.

Live findings (2026-09-27) that shaped the design:
- The task spec's EICs `10Y1001A1001A83F` (Germany, country) and `10YIT-GRTN-----B` (Italy, control area) return
  "No matching data" for A44. DE_LU = DE-AT-LU `10Y1001A1001A63L` up to delivery day 2018-09-30 and DE-LU
  `10Y1001A1001A82H` from 2018-10-01 (switch at 2018-09-30 22:00 UTC, no gap, no overlap). Italy has no national A44
  zone (the PUN is a GME index): `IT_NORD` `10Y1001A1001A73I` is the reference zone (explicit aliases `IT`, `IT_NORTH`).
- **ENTSO-E has (almost) no day-ahead prices for 2014:** DE-AT-LU, FR and IT_NORD start with delivery day 2015-01-05
  (Transparency Platform go-live), ES with 2014-12-11, PT with 2014-12-10. Those hours are stored as NaN.
- DE-LU/DE-AT-LU documents also carry classification sequence 2, a local 15-min auction with different prices
  (2024-01-02 00:00 CET: 74.93 vs. the SDAC 30.59 EUR/MWh) - 2 917 such series dropped for DE_LU.
- FR (from 2025-09-30) and IT_NORD (from 2025-01-01) publish the hourly SDAC price as four equal 15-min values before
  the 15-min go-live; 0 hours with intra-hour variation before 2025-10-01 in all zones.
- The API has no historical publication time (`createdDateTime` = request time), so publication is schedule-derived.

Coverage (delivery days 2014-01-01 → 2026-09-25 = 111 623 hours per zone; no hour needed a fill):

| Zone | EIC | First day | ok h | missing before start | missing after start | 15-min h | min / max EUR/MWh (CET) | neg. h |
|---|---|---|---|---|---|---|---|---|
| DE_LU | …A63L → …A82H | 2015-01-05 | 102 767 | 8 856 | 0 | 8 640 | −500.00 (2023-07-02) / 936.28 (2024-12-12 17:00) | 3 004 |
| ES | 10YES-REE------0 | 2014-12-11 | 103 367 | 8 256 | 0 | 8 640 | −15.00 / 700.00 (2022-03-08) | 1 546 |
| FR | 10YFR-RTE------C | 2015-01-05 | 102 767 | 8 856 | 0 | 8 664 | −496.86 / 2 987.78 (2022-04-04) | 1 785 |
| IT_NORD | 10Y1001A1001A73I | 2015-01-05 | 102 767 | 8 856 | 0 | 15 191 | 0.00 / 871.00 (2022-08-29) | 0 |
| PT | 10YPT-REN------W | 2014-12-10 | 103 343 | 8 232 | 48 (2015-03-27, 2015-09-13: whole days not served) | 8 640 | −9.83 / 651.00 | 994 |
| AT | …A63L → 10YAT-APG------L | 2015-01-05 | 102 767 | 8 856 | 0 | 8 640 | −500.00 (2023-07-02) / 919.64 (2022-08-29) | 1 743 |
| BE | 10YBE----------2 | 2015-01-05 | 102 767 | 8 856 | 0 | 8 664 | −500.00 (2019-06-08) / 933.28 (2026-06-24) | 1 937 |
| FI | 10YFI-1--------U | 2014-12-12 | 103 247 | 8 280 | 96 (2014-12-13 → 12-16, whole days not served) | 8 640 | −500.00 (2023-11-24) / 1 896.00 (2024-01-05) | 1 750 |
| IT_CSUD | 10Y1001A1001A71M | 2015-01-05 | 102 767 | 8 856 | 0 | 15 191 | 0.00 / 870.00 (2022-08-27) | 0 |
| IT_SUD | 10Y1001A1001A788 | 2015-01-05 | 102 767 | 8 856 | 0 | 15 191 | 0.00 / 870.00 (2022-08-27) | 0 |

AT, BE, FI, IT_CSUD, IT_SUD downloaded 2026-09-27 (step 2, same code and cache rules; AT drops 2 827 sequence-2 series
like DE_LU). Since then every ticker of the EUR sleeve has an active zone: `DOWNLOAD_ZONES` holds all 10 zones and
`power_zone_mapping` refuses at import any assignment to a zone outside it. Cross-check against `entsoe-py` 0.8.1 for the
five new zones (03/2016, 08/2022, 10/2025 = 15-min era): identical to the cent on every complete hour.

Independent cross-check against `entsoe-py` 0.8.1 (its own parser, SDAC sequence 1): 20 zone-years (2015, 2018, 2022,
2025 × 5 zones) - identical to the cent on every common hour. The only differences are the first hour of 31 December
(2022-12-30 / 2025-12-30 23:00 UTC), which `entsoe-py` drops or truncates at its internal year-block boundary; a
short-window `entsoe-py` query returns exactly our values (DE_LU 2025: 88.0825 = mean of 94.87 / 90.31 / 86.19 / 80.96).

Zone mapping (`power_zone_mapping.py`, registered before any price was laid against an equity series): one primary
zone per ticker of the EUR sleeve with an exposure category and a fit (`high` / `partial` / `reference` = regulated
grid, no direct day-ahead exposure). Task spec: RWE.DE, EOAN.DE → DE_LU; IBE.MC, ELE.MC, NTGY.MC → ES; ENGI.PA → FR;
ENEL.MI → IT_NORD; EDP.LS → PT. Further: A2A/IRE/HER → IT_NORD, ACE.MI → IT_CSUD (Lazio), ERG.MI → IT_SUD, EDPR.LS/SLR.MC
→ ES, VER.VI/EVN.VI → AT (DE-AT-LU until 2018-09-30), FORTUM.HE → FI, ELI.BR → BE; grids TRN/SRG/IG → IT_NORD,
RED/ENG → ES, RENE → PT (all `reference`). AT, BE, FI, IT_CSUD and IT_SUD: downloaded in step 2 (table above). Primary zones only - multi-zone weights (Fortum FI/SE, EDPR ES/PT/US, ERG IT/abroad) are open.

Limitations: `published_by_utc` is the regular deadline, not a measurement - partial decoupling days (second auctions,
later publication) are not modelled; 2014 needs another source (exchange data) if ever required; the hourly mean hides
the 15-min shape after 2025-10-01; the Italian zones were re-cut on 2021-01-01 (IT_NORD unaffected); ENTSO-E revisions
after the cached vintage are not tracked.

Tests: `tests/test_entsoe_fetcher.py` - 75 offline tests on synthetic A44 documents (mapping, DST schedule, batching,
parser incl. sequence/contract filter and A03, hourly aggregation, gap rule, validation, retry/backoff/pacing/token
redaction, cache, round trip, CLI). Mutation-checked: accepting sequence 2, partial fills of long gaps, UTC-date
delivery days, no A03 expansion, linear backoff, unredacted token, partial-hour means and fills across the 2018 split
each fail the suite. Full suite 301 passed (Python 3.12.14, pandas 3.0.6, numpy 2.5.3, pyarrow 25.0.1, requests 2.34.2).

### 4g. Power lead-lag & event study (branch `feature/fundamental-power-signals`)
**Status (2026-09-27): run once on real data - no robust lead-lag (result below, report `docs/POWER_LEAD_LAG_RESULTS.md`).** `src/analysis/power_lead_lag_analysis.py`
is the first module that lays day-ahead prices (§4f) against equity returns. It is an exploratory measurement, **not a DSR
trial** (no trading rule, no Sharpe, no parameter search; `data/dsr_trial_log.json` untouched). Blind protocol: the whole
specification `SPEC` (`v1-2026-09-27`, SHA-256 `bfe26bddfadb1e8c…`, pinned in `test_specification_is_frozen`) was committed
and pushed before the first run; the only runs so far used synthetic equity prices on the real calendar and real power
data (plumbing check: 0 of 500 per-ticker tests BH-significant, 5.4 % nominal p < 0.05). Changing `SPEC` after the first
real run is a research decision of its own (new version, documented).

Result of the single real run (2026-09-27, code `e52f40a` = the pushed pre-registration, spec unchanged; 2 565 signal
days, 1 381 declustered zone events, 3 062 ticker-events; JSON `data/fundamental/lead_lag_summary.json`):
- Cross-correlation: **0 of 500** per-ticker tests survive BH (smallest adjusted p 0.21; 8-19 nominal hits per family at
  6.25 expected). Pooled x_T ↔ raw return at T+1 / T+2 / T+3: generators −0.004 / +0.010 / −0.003, networks −0.015 /
  −0.009 / −0.014 (all |t| < 1.2). Only lag 0 is nominally significant and **negative** (networks −0.036, t −2.50) - and
  the pre-publication placebo lag −1 is as large (all names relative −0.012, t −2.34): a common factor, not a reaction
  to the auction.
- Event study (market model vs. leave-region-out sleeve), CAR [−1,+5]: spikes > +30 % generators +0.27 % (t 1.72),
  networks −0.29 % (t −1.59), all +0.19 % (t 1.42); drops < −30 % generators −0.14 % (t −0.69), networks +0.04 %
  (t 0.14). Day 0 |CAAR| ≤ 0.07 %; **0 of 40** group tests survive BH; thresholds ±20 % / ±50 % and the constant-mean
  model agree. Within-zone contrast generators − networks: spikes +0.53 % (p 0.042, nominal), drops +0.33 % (wrong sign).
- 2015-2019: nothing (|t| < 1.9 pooled, < 1.2 events). 2020-2026: a negative co-movement at lags −1, 0, 2, 3 (all relative,
  t −2.1 … −2.9; lag +1 −0.7) with an equally strong placebo → crisis regime, not lead-lag.
- Verdict: the daily lead-lag hypothesis "DA price leads utility returns by 1-3 days" is rejected (exploratory, no trial);
  the largest point estimates (≤ 0.5 %) are below a pair round trip (≈ 60-80 bps spread + FTT). No signal or veto
  changes. The 1 076 tests count as prior exploration for any future trial. Numbers re-computed with independent code.

```bash
docker compose --profile research run --rm bot-research python3 -m src.analysis.power_lead_lag_analysis             # → JSON + report
docker compose --profile research run --rm bot-research python3 -m src.analysis.power_lead_lag_analysis --no-write
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_power_lead_lag_analysis.py
```
Outputs: `data/fundamental/lead_lag_summary.json` (spec + hash, input checksums, code commit, all aggregates, event list,
test counts) and `docs/POWER_LEAD_LAG_RESULTS.md` (generated tables; only the block between `MANUAL-BEGIN`/`MANUAL-END`
is hand-written and survives regeneration).

Causal timing (checked row by row, `LeadLagDataError` on any violation):
- SDAC price of delivery day D published by D−1 13:00 CET/CEST (`published_by_utc`); equity close 17:30 CET/CEST on all
  eight venues of the sleeve. Grid = EUR sleeve calendar (≥ 50 % of the 25 names printed; 3 242 days 2014-2026).
- Signal day T = a trading day whose next trading day T⁺ is the next calendar day: the price "for trading day T+1" is then
  public at T 13:00, 4.5 h before the close of T. **Fridays and days before an exchange holiday are no signal days** (the
  next trading day's price is published on Sunday / the holiday, after the close) - 2 565 of 3 242 grid days (79 %).
- x_T = B(T⁺)/MA20(T⁺) − 1 with B = baseload of complete CET/CEST delivery days and MA20 over the 20 trading days before T⁺
  (weekday deliveries only - no weekend artefact; all inputs published before T 13:00; MA ≥ 5 EUR/MWh). Secondary signal
  d_T = B(T⁺)/B(T) − 1. Look-ahead test: rewriting every price after a cut leaves all earlier signals bit-identical.
- Returns: simple total returns of the adjusted close on the grid; a non-trading day of a name is NaN and its move lands
  on the next live day (gap ≤ 5). Lag k = return of the k-th grid day after T; k = 0 contains the 13:00 publication,
  k = −1 is a pre-publication placebo.

Statistics: per ticker × signal × return type (raw / relative to the leave-region-out sleeve) × lag −1…+3 Pearson,
Spearman, Newey-West t (5 lags), Benjamini-Hochberg q = 5 % per family (125 tests); pooled per firm type with
Driscoll-Kraay errors. Event study: |x_T| ≥ 30 % (sensitivity 20 % / 50 %), declustered per zone (≥ 7 grid days), day 0 = T,
market model on [−260, −11] (≥ 120 obs) against the equal-weighted sleeve outside the event's power region (DE_LU+AT,
ES+PT, IT zones, FR, BE, FI) - primary; constant-mean model secondary; CAR [−1,+5], [−1,−1], [0,0], [0,+1], [+1,+5]
(the last = drift tradable at the close of T); inference clustered by event date; within-zone contrast generators −
networks; sub-periods 2015-2019 / 2020-2026. Firm types from `power_zone_mapping` (registered before data contact):
generators = integrated + renewables (17), networks = power/gas grids (7), grid_retail = E.ON (1).

Tests: `tests/test_power_lead_lag_analysis.py`, 22 offline tests on synthetic data (timing incl. DST/holidays, look-ahead,
price floor, returns across holidays, benchmark, injected reactions at lag 0/2 recovered, injected abnormal returns
recovered by the market model, declustering, date clustering, end-to-end run + report, frozen spec, no trial-log contact).
Mutation-checked: Fridays as signal days, MA including the target day, lag off by one, benchmark including the own region,
disabled publication check, disabled declustering, estimation window without minimum size and zero instead of NaN on
holidays each fail the suite. Full suite 323 passed.

### 4h. Clean Spark / Dark Spread & margin lead-lag (branch `feature/fundamental-power-signals`)
**Status (2026-09-27): run once on real data - no robust margin lead-lag (report `docs/CLEAN_SPARK_SPREAD_RESULTS.md`,
JSON `data/fundamental/css_summary.json`).** Exploratory, **not a DSR trial**; `data/dsr_trial_log.json` untouched. Blind
protocol as in §4g: `css_lead_lag_analysis.SPEC` (`css-v1-2026-09-27`, SHA-256 `1fd913df3a51…`, pinned in
`test_study_specification_is_frozen`) committed in `8e1b2db` before the first run on real equity returns.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.commodity_fetcher            # fetch → parquet + manifest
docker compose --profile research run --rm bot-research python3 -m src.data.commodity_fetcher --verify   # offline checksums + schema
docker compose --profile research run --rm bot-research python3 -m src.analysis.clean_spark_spread       # annual CSS/CDS per zone
docker compose --profile research run --rm bot-research python3 -m src.analysis.css_lead_lag_analysis    # → JSON + report
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_clean_spark_spread.py
```
```python
from src.analysis.clean_spark_spread import load_commodities, hourly_margins, daily_margins
from src.data.entsoe_fetcher import load_power_prices
daily = daily_margins(hourly_margins(load_power_prices("DE_LU"), load_commodities()))   # css_base, cds_base, …
```

Commodity layer (`src/data/commodity_fetcher.py`; storage `data/fundamental/commodities/<key>_daily.parquet` gitignored,
`manifest.json` versioned, raw answers cached in `raw/`):

| Key | Source | Currency → stored | Coverage | Notes |
|---|---|---|---|---|
| `ttf` | Yahoo `TTF=F` (NYMEX Dutch TTF month future, ICE Endex settlement) | EUR → EUR/MWh | 2017-10-23 → 2026-09-25 | **no free EUR daily TTF before 10/2017 found** (EGSI/ICE Endex paid) → CSS 2014-2017 = NaN |
| `eua` | SendeCO2 yearly CSV | EUR → EUR/t | 2014 → 2026-09-25 | cross-checked vs. ICAP (median abs. diff 0.29 %, same day; 1 print > 5 % rejected: 2024-05-02) |
| `coal` | Yahoo `MTF=F` (API2 CIF ARA future) | **USD** → EUR/t via ECB rate of the same day | 2014 → 2025-12-26 | Yahoo stops 2025-12-26 → CDS ends 2025-12-31 |
| `eurusd` | ECB SDW `EXR.D.USD.EUR.SP00.A` | USD per EUR | 2014 → 2026-09-25 | 14:15 CET fixing, available 16:00 |
| `eua_icap` | ICAP Allowance Price Explorer, systems 33/34 (secondary) | EUR → EUR/t | 2014 → 2026-06-30 | verification only; element order `[USD, EUR]` checked against ECB |

Rules: currency asserted per source (Yahoo metadata, ECB series key, ICAP system currency + implied FX, SendeCO2 via the
ICAP cross-check, median > 2 % → `CurrencyError`); no USD ETF (KRBN), no ÷3 "normalisation", no constants. Weekday grid,
forward fill ≤ 3 trading days (`quality = ffill`, `source_date` kept), no backward fill; conflicting duplicate prints and
weekend prints rejected. `available_from_utc` = trading day 18:00 CET/CEST (coal 20:30, ECB 16:00); `commodity_asof()` is
a strict as-of join (a value available exactly at the decision time is not used).

Spread engine (`src/analysis/clean_spark_spread.py`): CSS = P − G/0.50 − 0.375·CO₂; CDS = P − (C/6.978)/0.38 − 0.85·CO₂
with API2 6 000 kcal/kg NAR = 6.978 MWh_th/t (without it the coal term is ≈ 7× too large). Hourly per zone; fuel = value
known strictly before the gate closure D−1 12:00, i.e. the settlement of the last trading day before the auction day
(auction T 13:00 → at most close T−1; Monday/weekend deliveries → Friday/Thursday), checked row by row
(`MarginDataError`). Daily baseload/peak (08-20) on complete CET/CEST days only. `MARGIN_LINKS` (registered before equity
contact): CSS - RWE, ENGI, ENEL, IBE, NTGY, ELE; CDS - RWE, FORTUM, EVN; renewable/hydro capture (CSS of the home zone) -
VER, EDPR, ERG, SLR; control - the 7 regulated grids.

Study design: signal day T as in §4g (T⁺ = next calendar day; fuel of M(T⁺) from before T, checked). Signals z20 =
(M(T⁺) − MA20)/SD20 (SD ≥ 0.5) and ΔM = M(T⁺) − M(T). Lags −1…+3, BH per signal × return type over the hypothesis lags
1-3 and separately over −1/0. Events: M − MA20 above the 80th / below the 20th percentile of the previous 250 signal days
(≥ 120), declustered 7 grid days; sensitivity 90/10, 95/5; CAR [−1,+5] market model vs. leave-region-out sleeve +
constant mean; contrast margin earners − grids within the same series; sub-periods 2017-2019 / 2020-2026.

Result of the single real run (code `8e1b2db`, 1 060 tests):
- Cross-correlation: **0 of 400** link tests BH-significant (smallest adjusted p 0.09). Pooled z20 ↔ raw return
  T+1 / T+2 / T+3: gas generators +0.006 / +0.013 / −0.009, coal −0.010 / −0.005 / −0.009, renewables +0.009 / +0.016 /
  −0.000, control grids −0.010 / −0.009 / −0.017 (all |t| < 1.4). Only nominal hit: control grids relative lag 2 (t −2.56).
- Event study: **0 of 50** group tests (market model) and 0 of 120 link tests BH-significant. Gas generators CAR [−1,+5]
  expansion +0.17 % (t 1.34), collapse +0.19 % (t 1.28, wrong sign); coal +0.20 % / −0.16 %. Largest: renewables after
  a margin collapse [+1,+5] −0.64 % (t −3.00, BH-p 0.15), not robust (95/5: +0.17 %).
- Verdict: the daily margin lead-lag hypothesis is rejected (exploratory, no trial); nothing tradable after a pair round
  trip (≈ 60-80 bps + FTT). The margin series is clean and usable as a regime variable (veto candidate) - any such rule is
  a new trial (N ≥ 6) with a forward test. 12 correlations re-computed with independent code (identical to 6 decimals).

Tests: `tests/test_clean_spark_spread.py`, 26 offline tests (currency/unit enforcement, ICAP element order, EUA
cross-check, ffill cap, DST availability, strict as-of, fuel dates per weekday, future-fuel invariance, formulas by hand,
23-h day, causal percentiles, injected lead-lag recovered at lag 2 only, report/JSON round trip, isolation). Mutation-
checked (9 mutations, each fails the suite). Full suite 349 passed.


### 4i. Frontier 1 - intraday post-auction impulse 13:00-17:30 CET (branch `feature/fundamental-power-signals`)
**Status (2026-09-27): run once on real data - no post-auction impulse, all four variants FAIL (report
`docs/INTRADAY_IMPULSE_RESULTS.md`, JSON `data/fundamental/intraday_summary.json`).** Exploratory dev measurement, **not a
DSR trial** (`data/dsr_trial_log.json` untouched): the 730-day Yahoo 1h window (2024-09-30 → 2026-09-25) lies inside the
consumed holdout of the EUR sleeve (§4d), so this is dev work; Sharpe, PSR and DSR (N = 6) are informational only. Blind
protocol as in §4g/§4h: `intraday_auction_impulse.SPEC` (`intraday-v1-2026-09-27`, SHA-256 `cfe622f339e8…`, pinned in
`test_specification_is_frozen`) committed in `9abe9bd` before the first run on real returns; before that only synthetic
prices on the real bar timestamps (`--plumbing`; 30 seeds: pooled E1→A t mean 0.09, sd 0.83, 0 of 30 with |t| > 1.96).

Result of the single real run (code `9abe9bd`, 3 165 ticker signal days 2024-09-30 → 2026-09-24, 1 503 events = 795 spikes
+ 708 drops on 387 signal days, 300 tests):
- Primary E1 (13:00 open) → Exit A (official close), signed: **−1.4 bps per trade** (date mean −0.04 bps, t −0.01, 95 % CI
  [−6.1, +6.1] bps; hit rate 48 %). Spikes +4.0 bps (t 0.86), drops −7.5 bps (wrong sign); hourly-MTU −3.3 / 15-min-MTU
  +0.4 bps. Net at the primary cost −46.4 bps (t −14.5); without any spread (commission only) still −11.4 bps (t −3.2).
  The CI excludes every effect that could pay the round trip - falsified, not underpowered.
- Path E1 → 14:00 / 15:00 / 16:00 / 17:30: −1.8 / −2.0 / −0.7 / −1.4 bps (market-model excess alike); publication hour
  12:00 → 13:00 −1.9 bps (t −1.47, no reaction missed by the 13:00 entry); placebo 09:00 → 12:00 −8.9 bps (t −1.17);
  event vs. non-event days all |t| ≤ 1.0. E2 → A +0.5 bps, Exit B (T+1 open) −3.7 / −1.8 bps gross, −61 / −59 bps net.
- 0 of 14 per-ticker tests BH-significant (smallest p_BH 0.20); the only nominal hits, IBE.MC / ELE.MC drops −13.9 / −14.9
  bps (t −2.3 / −2.2), have the wrong sign. Thresholds ±10 % / ±30 %: −1.7 / −1.9 bps gross. Largest estimates in trade
  direction: 15-min era spikes E2 → A +15.7 bps (t 2.23), E2 → B +20.5 bps (t 2.03) - 2 of 300 cells, drops of the same
  period wrong-signed, both below the cost.
- Strategy view (informational): Sharpe −10.2 at the primary cost (−3.4 at EDGE cost), PSR = DSR (N = 6) = 0.000.
- Execution finding: EDGE on the 1h bars gives 2.4-4.6 bps spread for the liquid names (VER.VI 13.4 bps), far below the
  30-40 bps reference - irrelevant for this verdict (net negative even at zero spread), but the cost model of any
  future intraday stage (§4e stage-6 hurdle) should be calibrated on quote data, not on bar estimators.
- Verdict: Frontier 1 (post-auction impulse) is rejected as an exploratory dev measurement; no rule, veto or trial, no
  recalibration on this material. Reading: the day-ahead print is largely predictable before 12:00 (forwards, weather,
  gas) and a single delivery day is ≈ 1/365 of a hedged generator's annual output - consistent with §4g (day-0 reaction
  ≤ 0.07 %). Numbers re-computed with independent code (all 1 503 trades identical to < 1e-8 bps); the official daily
  bars equal the daily snapshot `data/daily/2026-09-27` to 0.000 bps.
Not the pair branch of §4e: single-name directional trades on the 8 core generators (RWE, IBE, ENGI, ENEL, EDP, FORTUM,
ELE, VER - all `integrated` in `power_zone_mapping`).

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher            # 8 names + ^STOXX50E (merge)
docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher --verify   # offline checksums + schema
docker compose --profile research run --rm bot-research python3 -m src.analysis.intraday_auction_impulse --plumbing 7   # synthetic
docker compose --profile research run --rm bot-research python3 -m src.analysis.intraday_auction_impulse                # → JSON + report
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_intraday_fetcher.py tests/test_intraday_auction_impulse.py
```

Data layer (`src/data/intraday_fetcher.py`): per ticker yfinance 1h (`auto_adjust=False`, `prepost=False`, 729 days back
from the as-of date; Yahoo serves 730) plus the official daily bars (opening/closing auction prices, dividends, splits;
45 days of lead). Stamps are converted to Europe/Berlin and stored **as delivered** - never re-stamped onto the hour;
`bar_end` = min(start + 1 h, 17:30); only complete sessions (close + 30 min). Storage
`data/intraday/{1h,1d}/<TICKER>_<interval>.parquet` (gitignored; `^STOXX50E` → `IDX_STOXX50E`) + versioned
`data/intraday/manifest.json` (SHA-256 and content hash per file, request, soft report, 1h-vs-official cross-check,
library versions). Yahoo drops hourly history after 730 days, so the stored files are the vintage: a rerun **merges**
(stored sessions keep their first vintage, only new sessions are appended, overlap differences reported), `--refresh`
replaces. The files are not reproducible from the API - back them up.
Vintage 2026-09-27 18:16 UTC: 497-508 sessions per name, no split, dividends on their ex-dates. Structural findings
(timestamps and session prices only, no signal contact):
- VER.VI stamps its bars at hh:55 (08:55 … 16:55) → the first causal post-auction price is the 13:55 open.
- EDP.LS has no 1h bar for the first trading hour (first stamp 10:00 CET; first 1h open ≠ official open in 98 % of sessions).
- The last 1h bar lacks the closing auction on Xetra, BME, Euronext Paris, Borsa Italiana and Wiener Börse (last 1h close
  = official close in 5-10 % of sessions, median gap 11-15 bps, VER 27 bps); Lisbon and Helsinki include it → session
  open/close are taken from the official daily bars, the 1h bars carry entry and path.
- The first 1h bar reports volume 0 on most venues (Yahoo quirk; prices valid).

Study design (`src/analysis/intraday_auction_impulse.py`, all hard-checked per row, `ImpulseDataError`):
- Signal day T = session of the ticker whose next session is the next calendar day (auction T 13:00 prices trading day
  T+1; Fridays / pre-holidays excluded). x_T = B(T+1)/MA10 − 1, B = complete CET/CEST delivery-day baseload, MA10 over
  the 10 sessions before T+1 (all published by T−1 13:00), MA ≥ 5 EUR/MWh; spike x_T > +20 % → long, drop < −20 % → short.
- E1 = open of the first 1h bar starting at or after 13:00 (≤ 14:00; VER 13:55), E2 = close of that bar (latency variant);
  path checkpoints 14:00/15:00/16:00 = last close ending by then; Exit A = official close T (17:30 auction), variant =
  last 1h close; Exit B = official open T+1 (dividend/split adjusted). Placebo = official open → last close by 12:00 (the
  SDAC results usually appear ≈ 12:42-12:57, 13:00 is the deadline); the publication hour 12:00 → E1 is reported apart.
- Costs per round trip: spread 35 bps (project reference, band 30-40) or causal EDGE (20 sessions of 1h bars), commission
  2 × 2.50 EUR at 5 000 EUR = 10 bps (2 500 / 10 000 EUR as sensitivity), FTT only on overnight trades (purchase leg via
  `cost_model`: long at T, short cover at T+1; ES/IT/FR tax the net daily purchase → a day trade is untaxed).
- Market model vs. EURO STOXX 50 1h (β from the same window of the 60 prior sessions, ≥ 40, [0, 2]); inference on the
  mean per signal day (Newey-West 5 lags, Wilcoxon), per ticker × sign BH q = 5 %; control event vs. non-event days;
  sub-periods by delivery day: hourly MTU (≤ 2025-09-30) vs. 15-min MTU (≥ 2025-10-01); thresholds ±10 %/±30 % reported only.
- Verdict per entry × exit (pre-registered): PASS ⇔ pooled signed gross mean > 0 with t ≥ 1.96, mean net per trade at the
  primary cost > 0, spikes and drops each > 0, both sub-periods > 0. PASS would only qualify a pre-registered forward
  paper trial (N ≥ 6), never a live signal.

Tests: `tests/test_intraday_fetcher.py` (16) and `tests/test_intraday_auction_impulse.py` (26), offline on synthetic
Yahoo-shaped frames: time zones incl. DST (Lisbon/Helsinki/hh:55), bar_end cap, incomplete sessions, currency, merge
vintage, checksum round trip, retry backoff, signal calendar (Fridays/holidays), MA without the target day, look-ahead
invariance, late publication, E1 never before 13:00 (VER 13:55), placebo end, dividend-adjusted Exit B, benchmark timing,
costs/FTT dates, causal EDGE and β, date clustering, cap-3 selection, injected post-auction jump recovered (PASS) and
no/small effect (FAIL), report round trip, no trial-log access. Mutation-checked: 13 study mutations (entry before the
publication, MA incl. target, Fridays, FTT on day trades, short FTT at T, placebo to 13:00, unlagged β, EDGE incl. T, no
dividend, sign ignored, no date clustering, publication check off, benchmark before the ticker time) and 7 data-layer
mutations (no Berlin conversion, ceil re-stamping, uncapped bar_end, incomplete sessions kept, merge overwriting the
vintage, no checksum, aligned instead of positional copy) each fail the suite. Full suite 391 passed.

### 4j. Frontier 2 - commodity futures spread engine: TTF / EUA / coal / power proxy (branch `feature/fundamental-power-signals`)
**Status (2026-09-27): run once on real data - no tradeable futures-spread edge, all three families FAIL (report
`docs/COMMODITY_FUTURES_RESULTS.md`, JSON `data/fundamental/futures_summary.json`).** Specification frozen and committed
in `7ecc8fd` before the first run on real prices (not pushed from the session - push pending).
Exploratory dev backtest, **not a registered DSR trial** (`data/dsr_trial_log.json` untouched - the repository copy is
stale, §4d); DSR at N = 14 = 5 registered trials (server log) + the 9 variants of this study. Motivation: the equity
sleeve delivers no alpha (hedged generators, FTT, §4d/§4g-§4i) → trade the commodity legs directly (futures: no FTT).

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.futures_fetcher            # stores → parquet + manifest
docker compose --profile research run --rm bot-research python3 -m src.data.futures_fetcher --verify   # checksum + schema, offline
docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine --plumbing 7     # synthetic
docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine --power-check 20 # synthetic
docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine                # → JSON + report
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_futures_fetcher.py tests/test_commodity_futures_engine.py
```

Data layer (`src/data/futures_fetcher.py`, no network; storage `data/fundamental/futures/futures_continuous_daily.parquet`
gitignored, `manifest.json` versioned with the SHA-256 of every upstream file): trading grid = weekdays with an own TTF
**and** EUA print (2 222 days 2017-10-23 → 2026-09-25); row t = settlements of t (18:00 CET, coal 20:30) and the
day-ahead baseload of delivery day t (published t−1 13:00, checked per row); changes between consecutive grid days.

| Leg | Series in the repo | Stands for | Lot | Tradeable | Roll window (f = first weekday of the month) |
|---|---|---|---|---|---|
| `ttf` | Yahoo TTF=F (§4h) | ICE Endex TTF Month | 730 MWh | yes | f−2 … f neutralised (311 changes) |
| `eua` | SendeCO2 (§4h) = **spot** | ICE EUA Dec (front December) | 1 000 t | yes (carry not modelled) | – |
| `coal` | Yahoo MTF=F, USD → EUR (§4h), ends 2025-12-31 | ICE Rotterdam Coal (API2) Month | 1 000 t | yes | f−1 … f+1 neutralised (277 changes) |
| `power` | ENTSO-E DE_LU day-ahead baseload (§4f) | EEX Phelix-DE Base Month - **not in the data** | 730 MWh | **no** | – |

Data-layer findings before the freeze (price levels only, no spread traded):
- **TTF=F is spliced at expiry**: the switch to the next contract shows on the last weekday of the month (2019-07 … 10:
  +11.7 / +17.7 / +31.7 / +15.8 %, 2020-05 +22.3 %); raw |Δln| 4.1 % in the window vs. 3.3 % otherwise, the neutralised
  changes sum to +112 log-% - an MR backtest on the raw series would book the contango of the curve as PnL.
- **MTF=F switches at the start of the month** (|Δ| 4.2 % on the first weekday vs. 0.4-1.2 % at month end).
- **SendeCO2 is spot, not the December future**: SendeCO2/ICAP − 1 is a carry saw-tooth (2023-2026 −3.3 % in January
  → ≈ 0 in December; ≈ 0 in 2014-2021) → front-December proxy without roll gap, carry (≤ 3.5 % p.a.) not modelled.
- **No power futures series exists in the repository** (EEX settlements are paid data). The day-ahead baseload is the
  spot price of a non-storable commodity: each price belongs to one delivery day, its day-to-day change is not the PnL
  of any position. Kept as requested, flagged `tradeable = False`, reported per leg.

Study (`src/analysis/commodity_futures_engine.py`, `SPEC` `futures-v1-2026-09-27`, SHA-256 `160a46aaf721…`, pinned in
`test_specification_is_frozen`):
- Spreads: CSS = P − G/0.50 − 0.375·E, CDS = P − (C/6.978)/0.38 − 0.85·E (EUR/MWh_el, quoted levels), TTF↔EUA
  s = ln G − β·ln E with β from the TRAIN log-OLS (Engle-Granger p on TRAIN). z_W over W ∈ {20, 60, 120} grid days.
- Rule: entry 2.0 ≤ |z| < 3.8 (z > 0 → short spread = short power / long gas + EUA; ttf_eua short TTF / long EUA),
  reversal |z| ≤ 0.5, hard stop 3.8, time stop clip(⌈2.5·t½⌉, 5, 120) grid days (OU t½ on TRAIN); signal at the
  settlement of t, fill at the settlement of the next grid day; one position per variant; window end closes.
- Size: gross notional 1 000 000 EUR at entry (css/cds physical formula ratio, ttf_eua β-neutral), capital 1 000 000
  EUR; daily PnL = Σ q·Δp (roll-neutralised); Sharpe √252 on net daily MtM returns.
- Costs: 2.0 bps round trip per leg (half per fill), 1.25 EUR per lot, leg and fill (fractional lots), FTT 0;
  sensitivity 0 / 2 / 5 / 10 / 25 bps, break-even spread.
- Protocol: 2018-01-02 → 2026-09-25 (CDS to the last coal print), 60/40 chronological, embargo = longest possible
  holding (max time stop + 1), W* per family = best TRAIN net Sharpe (ties → larger W), TEST from a flat book.
- Verdict per family (W*): PASS ⇔ every leg tradeable · premise (ttf_eua: EG p ≤ 0.05, β ≥ 0.05) · TEST net Sharpe > 0 ·
  TEST DSR ≥ 95 % (N = 14, V[SR] = max(cross-variant variance, 1/(T−1))) · TEST net PnL > 0 at 10 bps · FULL net PnL
  outside 2022 > 0. Reading: FAIL with TEST Sharpe ≤ 0 = falsified; FAIL on the DSR alone = not proven. With the power
  proxy CSS/CDS cannot PASS by construction - the tradeability diagnostics (lag-1…5 autocorrelation of every leg's
  changes, leg decomposition of every variant) quantify how much of their PnL is the non-tradeable spot leg.
- Power of the rule (synthetic, real calendar, `--power-check 20`, before any real run): martingale prices pass in 0 %
  of runs (all families); an injected tradeable TTF↔EUA OU edge (t½ 5 days, sd 8 %, median TEST net Sharpe 1.82) passes
  in 15 % - the DSR hurdle at N = 14 on ≈ 3 years of TEST needs a net Sharpe ≈ 2.4. Plumbing (martingale seeds 1-4):
  no PASS, TEST Sharpe scattered around 0.

Result of the single real run (code `7ecc8fd`, spec unchanged; 2 175 grid days 2018-01-02 → 2026-09-25; TRAIN to
2023-03-28, embargo 121 grid days, TEST 2023-09-25 → 2026-09-25, CDS to 2025-12-31):
- **CSS / CDS - apparent alpha of a spot price, not tradeable.** FULL net +11.0 … +15.7 m EUR on 1 m EUR capital (Sharpe
  1.49-1.79, hit rate 71-82 %); TEST (W* = 120) Sharpe 1.73 / 1.56, PSR ≥ 99 %, DSR 55.6 % / 43.7 % (SR0 1.66). The power
  leg delivers 98-103 % of every variant's gross PnL (css_W20: +15.42 m of +15.40 m; gas + EUA −17 k); the tradeable legs
  of the same trades reach net Sharpe −0.44 … +0.33 (FULL, post-hoc). Day-ahead changes mean-revert mechanically (ACF
  lag 1/2: power −0.13/−0.19, CSS unit −0.17/−0.24; TRAIN t½ CSS 2.4, CDS 6.6 days) - each change compares two delivery
  days, no position can hold the price of day t. FAIL on `tradeable` (pre-registered) and on the DSR.
- **TTF ↔ EUA - falsified.** Premise missed (β 1.158, Engle-Granger p 0.33 on TRAIN, t½ 118 days); FULL Sharpe −0.29 /
  −0.36 / −0.31 (W20/60/120), TRAIN −0.35 / −0.48 / −0.38, TEST W* = 20: −0.19, −85 923 EUR on 28 trades, DSR 0.1 %;
  negative already at 0 bps (FULL −0.71 … −1.14 m EUR); MaxDD −1.03 … −1.56 m EUR (2021/22 break of TTF against EUA).
- Power check: martingales 0/20 PASS, injected tradeable OU edge 3/20 (DSR hurdle ≈ Sharpe 2.4) - irrelevant for
  TTF↔EUA, whose point estimates are negative. Costs (2 bps, 1.25 EUR/lot) are optimistic for power futures and 2022;
  they change no verdict.
- Verdict: Frontier 2 rejected in this form; no rule, veto or trial, no recalibration on 2018-2026. The CSS/CDS futures
  question is **not testable with the repository's data** (needs EEX Phelix-DE settlements and per-contract TTF) - any
  new attempt is a new pre-registration with a forward test. Numbers re-computed with independent code (css_W20/W120,
  cds_W20, ttf_eua_W20/W60, FULL + TEST: trades, net PnL to the cent, Sharpe to 6 decimals identical).

Tests: `tests/test_futures_fetcher.py` (14) and `tests/test_commodity_futures_engine.py` (21), offline on synthetic
frames: roll calendar (month anchor, holiday gap), neutralisation, grid without forward-filled days, power proxy =
delivery day t published t−1 13:00, incomplete power days, unit/currency, validation (unneutralised roll, late power
publication, ffill grid day), EUA carry basis, store/load/checksum; formulas by hand, z inclusive of t and invariant to
later prices, direction-aware exits, fill at the next settlement and MtM timeline by hand, roll day without PnL,
window-end close, costs and sizing by hand (incl. negative power price), trades invariant to later prices, metrics
arithmetic, DSR with the variance floor, W* ties, verdict rule by rule, injected OU edge recovered while CSS/CDS fail on
tradeability, martingales never pass, power check, report/JSON round trip, no trial-log access. Mutation-checked: 22
mutations (fill at the signal-day price, entry on the last day, full spread per fill, half commission, direction-blind
hard stop, entry beyond the stop, tradeability ignored, DSR without the study variants / without the floor, W* ties to
the smaller window, z with look-ahead, no window-end close, sizing on signed power, zero embargo, stress check at the
primary cost, roll not neutralised, roll flag off by one, ffill days on the grid, power proxy of day t+1, publication
check off, incomplete power days kept, time stop off by one) each fail the suite. Full suite 426 passed.

### 4k. Frontier 3 - renewable imbalance & grid shock engine (branch `feature/fundamental-power-signals`)
**Status (2026-09-28): run once on real data - no tradeable imbalance impulse, 0 of 25 pre-registered verdicts PASS,
0 of 136 BH-family tests significant (report `docs/RENEWABLE_IMBALANCE_RESULTS.md`, JSON
`data/fundamental/imbalance_summary.json`).** Exploratory dev measurement, **not a DSR trial** (`data/dsr_trial_log.json`
untouched): 2018-2026 lies inside the consumed holdout of the EUR sleeve (§4d), the 1h window inside the window of
Frontier 1 (§4i). Blind protocol as in §4g-§4j: `renewable_imbalance_engine.SPEC` (`imbalance-v1-2026-09-28`, SHA-256
`7f7d67322393…`, pinned in `tests/test_renewable_imbalance.py::test_specification_is_frozen`) committed in `d43cdf3`
before the first run on real returns (not pushed from the session - push pending); before that only synthetic equity
prices on the real calendars and the real imbalance data (`--plumbing`, `--power-check`).

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher                  # DE_LU ES FR → parquet + manifest
docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher --download-only --time-budget 150  # raw cache only
docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher --verify         # checksums + schema, offline
docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher --tickers EDPR.LS SLR.MC ERG.MI  # 1h store (merge)
docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine --plumbing 7        # synthetic
docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine --power-check 10    # synthetic
docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine                     # → JSON + report
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_imbalance_fetcher.py tests/test_renewable_imbalance.py
```

Data layer (`src/data/imbalance_fetcher.py`; storage `data/fundamental/imbalance/<ZONE>_wind_solar_2018_2026.parquet`
gitignored, `manifest.json` versioned, raw answers gzip-cached in `raw/<ZONE>/`, vintage 2026-09-28 - ENTSO-E revises
generation data silently, the raw cache pins it):

| Series | Request | Publication bound (Reg. 543/2013; schedule-derived, not measured) |
|---|---|---|
| `actual` | A75, processType A16, one request per psrType (B16 solar, B18 wind offshore, B19 wind onshore) | MTU end + 1 h (Art. 16(1)(b)) → hour end + 1 h |
| `forecast_da` | A69, processType A01 (all types) | D−1 18:00 CET/CEST (Art. 14(1)(d)) |
| `forecast_id` | A69, processType A40 (all types; ENTSO-E keeps the last update only) | hour start |

Rules: yearly batches (CET/CEST), transport of `entsoe_fetcher` (pacing, backoff, token only from `ENTSOE_API_KEY`,
redacted); own parser: generation series only (`inBiddingZone_Domain` = requested EIC; the A75 one-point consumption
series with `outBiddingZone_Domain` are dropped and counted), unit MAW, A03 expanded (a point holds until the next
position, the last until the period end); hourly mean over complete hours only (finest complete resolution, conflicting
MTUs → missing), no fill of any kind; `delta_{da,id}_mw` = actual − forecast, `_pct` only for forecasts ≥ 100 MW; hard
validation on fetch and load (schema, gap-free UTC grid, schedule columns, n_mtu ↔ NaN, deltas, no actual retrieved
before its bound); `load_imbalance(..., as_of=t)` masks every value published after `t`.

Live findings 2026-09-28 (levels only, no equity contact):
- DE-LU bidding zone (`10Y1001A1001A82H`) has A75 and A69-A01 only from delivery day 2018-10-01 (DE-AT-LU before); the
  country **Germany `10Y1001A1001A83F`** has every series 2018-2026 → `DE_LU` = Germany throughout (DE-LU = DE + LU to
  the MW on 2025-06-01; LU = 0.6 % of the solar, 0.4 % of the wind output) - no structural break at the 2018 split.
- Coverage 2018-01-01 → 2026-09-25 (76 559 h per zone): DE complete for all 3 series × 3 types (15-min MTUs); ES and FR
  switch from 60 to 15 min in 2025; missing actual hours ES 50, FR 40-51; missing DA-forecast hours ES 169 (solar) /
  385 (wind, 312 of them in 2026), FR 379-424 (mostly 2019-2021); the intraday forecast starts 2018-02-12 (ES) and
  2018-04-27 (FR). FR offshore wind only from 2023-05-31 (actual) / 2023-08-06 (forecast) → stored, not tested.
- Hourly Δ (actual − DA forecast): sd DE solar 968 / wind onshore 1 555 / offshore 689 MW, ES 865 / 1 028, FR 870 / 850;
  corr(actual, forecast) 0.93-0.996. Yearly bias up to −543 MW (FR wind 2024) and −695 MW (ES wind 2026) → the z-score
  is de-meaned over the previous 60 days. ES solar reports a constant ≈ 9 MW at night (runs ≥ 6 h, 00-08 h only).

Study (`src/analysis/renewable_imbalance_engine.py`, all timing hard-checked per trade, `ImbalanceStudyError`):
- Window deviation Δ_w(d) = mean over the window hours of (actual − DA forecast), windows `pre` 08:00-12:00 and `post`
  12:00-16:00 CET/CEST, strictly per generation type. Valid only with every hour present, no actual of exactly 0 MW
  against a forecast ≥ 100 MW (feed outage) and no constant actual over the window. z = (Δ − mean)/sd over the valid
  windows of the 60 calendar days before d (≥ 40). Shock A (under-supply) z ≤ −2, shock B (over-supply) z ≥ +2.
  Known at window end + 1 h: `pre` 13:00, `post` 17:00.
- Mapping (registered in `SPEC.links` before any return contact): group A long on shock A - RWE.DE and VER.VI on
  DE_LU (solar, wind onshore, wind offshore; VER = Austrian hydro in the coupled DE-AT market), ENGI.PA on FR (solar,
  wind onshore); group B short on shock B, own technology only - EDPR.LS on ES (wind onshore, solar), SLR.MC on ES
  (solar), ERG.MI on FR (wind onshore; home market IT out of scope, fit `partial`). 12 links, 5 group × type hypotheses.
- Cells: 1h `pre|E1→C0` (open of the first bar from 13:00, VER 13:55 → official close 17:30; primary) and `pre|E2→C0`
  (latency); EOD `pre|C0→C1`, `pre|C0→C2`, `post|C0→C1`, `post|C0→C2` (official close d → close of the 1st / 2nd next
  live session; primary) and `post|O1→C1/C2` (open of the next session; latency). Day-0 diagnostics (not tradable):
  `pre|O0→12:00`, `pre|C−1→C0`, `post|C−1→C0`. Samples: EOD signal days 2018-01-01 → 2026-09-25 (daily snapshot
  2026-09-27, adjusted), 1h 2024-09-30 → 2026-09-25 (1h store; EDPR.LS, SLR.MC, ERG.MI added 2026-09-28 by merge).
- Excess returns: 1h market model vs. EURO STOXX 50 (β 60 sessions, ≥ 40, [0, 2]); EOD vs. the equal-weighted EUR
  sleeve outside the ticker's power region (§4g; β 250 grid days, ≥ 120, [0, 2]). Costs: spread 35 bps (band 30-40,
  EDGE for the 1h cells) + 2 × 2.50 EUR at 5 000 EUR = 10 bps + FTT on overnight trades only (purchase leg via
  `cost_model`: long → entry date, short → cover date); borrow not modelled.
- Inference: mean per signal date; SE = max(Newey-West 5 lags, iid), Student-t p with n_dates − 1 df - Newey-West alone
  gave t = 5.6 on 13 dates of a synthetic null (negative sample autocorrelation) before the freeze, so the rule was
  tightened before any real return was seen. Benjamini-Hochberg q = 5 % over one family per return type: 5 group × type
  hypotheses and 12 links × all 8 cells (only tests with ≥ 10 trades on ≥ 10 dates).
- Pre-registered verdict per group × type × primary cell (25): PASS ⇔ ≥ 10 trades on ≥ 10 dates · gross signed mean
  > 0 with t ≥ 1.96 and p_BH < 5 % · mean net > 0 at the primary cost · excess > 0 · both sub-periods > 0 (EOD
  2018-2021 / 2022-2026, 1h 2024-10→2025-09 / 2025-10→2026-09) · latency variant > 0. A PASS would only qualify a
  pre-registered forward paper trial (N ≥ 6), never a live signal or veto.
- Diagnostics (nominal p only): day-0 reaction, opposite shock with the same position, thresholds ±1.5σ / ±2.5σ,
  intraday forecast A40 instead of day-ahead, cost scenarios, strategy view (one trade per ticker-day, cap 3 by |z|,
  informational DSR at N = 30 = 5 registered trials + 25 verdict hypotheses).
- Power (synthetic prices on the real calendars and real imbalance signals, before the freeze; `--power-check 10`):
  martingale prices 0 of 250 verdicts PASS, 0 BH-significant family tests in any seed; an injected tradeable EOD edge of
  60 bps on the next session (15 bps above the round trip) → 72 % of all verdicts PASS (EOD cells 50-100 %, the
  non-injected 1h cells 0 %); 100 bps → every EOD verdict PASS. Signal (real imbalance, no returns): 110-150 shock-A
  and 53-100 shock-B calendar days per zone × type × window (2018-2026), skewed to under-supply (z P1 −2.7 … −3.7,
  P99 +2.3 … +2.9); valid windows ≥ 99.4 %, 1 glitch window, 0 frozen windows.

Result of the single real run (code `d43cdf3`, spec unchanged; EOD signal days 2018-02-10 → 2026-09-25 on the daily
snapshot 2026-09-27, 1h 2024-09-30 → 2026-09-25; 477 tests):
- **Verdicts 0 / 25 PASS; BH family 0 / 136 (raw, smallest p_BH 0.372) and 0 / 136 (excess, 0.464).**
- EOD T+1/T+2 (73-268 trades per hypothesis): gross −17 … +55 bps in all 20 cells, net at the primary cost negative in
  19 of 20 (exception A/offshore `pre|C0→C2` +10.0 bps, t 0.35). A/solar −11.4 … +11.0 bps (|t| ≤ 0.62, below the
  unconditional long drift of RWE/VER +8.3/+8.7 bps per day, post hoc); A/wind onshore +5 … +19 bps with the sign
  flipping between 2018-2021 (+29 … +69) and 2022-2026 (−7 … −33); A/wind offshore +17 … +55 bps (t ≤ 2.27) but not
  direction-specific - the same long position also earns after offshore *over*-supply (opposite shock `post|C0→C2`
  +46.7 bps, t 2.35): drift / common factor of RWE/VER, not forecast-error information; B (short renewables) wrong
  sign in 6 of 8 EOD cells.
- 1h 13:00 → 17:30 (32-51 trades per hypothesis): B/wind onshore +55.9 bps (t 2.70, p_BH 0.372; E2 +55.6), net +10.9
  (t 0.53) on 32 trades (EDPR 16, ERG 16); halves at ±1.5σ (+25.1, t 1.55), +21.6 (t 0.78) with the A40 forecast, and
  the opposite shock earns similarly (B/solar +42.4, t 1.67) - the afternoon down-drift of the renewables 2024-2026
  (short 13:00 → close on all sessions: EDPR +12.5, SLR +13.0, ERG +6.2 bps, post hoc). A/wind onshore +24.3 (t 2.63),
  net −20.7.
- Day 0 (not tradable): the co-movement is contemporaneous - after afternoon under-supply group A closes higher on the
  same day (solar +31.5 bps, t 2.37; wind onshore +27.3, t 2.01), offshore under-supply moves it during the morning
  window (+39.4, t 2.50); no follow-through at T+1/T+2. Real-time generation and intraday power prices are priced
  before ENTSO-E publishes the actuals.
- Falsified vs. not proven: for 13 of 25 verdicts the upper 95 % bound (date means) lies below the cost hurdle
  (45 bps + FTT) - A/solar and A/wind onshore completely, B/wind EOD three times; A/offshore, B/solar (17-61 signal
  dates) and B/wind `pre|E1→C0`, `pre|C0→C2` are not excluded (upper bounds 48-100 bps) but show no direction-specific
  evidence. Strategy view: all 10 baskets net Sharpe −2.25 … −0.23, DSR (N = 30) ≤ 0.9 %.
- Verdict: Frontier 3 rejected as an exploratory dev measurement; no rule, veto (weather veto layer included) or trial;
  no recalibration on this material; the 477 tests count as prior exploration. Numbers re-computed with independent
  code for four verdict cells (trades and means identical to 4 decimals, t identical or ±0.011 = small-sample factor of
  Newey-West). After the run only the report legend changed (t = SE max(Newey-West, iid)), no number.

Tests: `tests/test_imbalance_fetcher.py` (34) and `tests/test_renewable_imbalance.py` (29), offline and synthetic (A03/A01 parser,
consumption series, DST publication schedule, complete-hour aggregation, percentage floor, point-in-time masking,
retry/redaction, raw cache without token, store/verify; window Δ by hand in CET and CEST, validity rules, z strictly
from prior days, EOD points across a holiday incl. the benchmark compounding, direction/cost/FTT dates, look-ahead
check, E1 13:00 / VER 13:55, SE never below iid, exact BH family, injected effect recovered + PASS, null FAIL, report
round trip). Mutation-checked: 21 mutations (A03 not expanded, consumption kept, actual lag 0, DA deadline 12:00,
incomplete hours kept, percentage floor ignored, point-in-time 1 h late, z including day d, window shifted by 1 h,
look-ahead check off, short FTT at entry, direction ignored, Newey-West-only SE, no BH, leave-one-out benchmark, O1 =
same-day open, min-dates filter off, glitch rule off, 1h entry at 12:00, excess without β, verdict ignoring net) each
fail the suite. Full suite 489 passed.

### 4l. Modul A - multi-factor feature store & LightGBM regime engine (branch `feature/fundamental-power-signals`)
**Status (2026-09-29): run once on real data - no fundamental information, 0 of 6 pre-registered verdicts PASS, Modul A
FAIL; 0 of 37 features and 0 of 666 interactions above their null importance (report `docs/ML_FEATURE_STORE_RESULTS.md`,
JSON `data/fundamental/ml_summary.json`).** Exploratory dev measurement, **not a DSR trial**
(`data/dsr_trial_log.json` untouched): 2018-2026 lies inside the consumed holdout of the EUR sleeve (§4d). Blind protocol
as in §4g-§4k: `ml_alpha_engine.SPEC` (`ml-v1-2026-09-29`, SHA-256 `709d70e14631…`, pinned in
`tests/test_ml_alpha_engine.py::test_specification_is_frozen`) and the feature-store configuration (`features-v1-2026-09-29`,
SHA-256 `2c9c4f9685a2…`, pinned in `tests/test_feature_store.py::test_config_is_frozen`) were committed in `f9b6fce`
before any model saw the real target; before that only synthetic targets on the real features (`--plumbing`,
`--power-check`, `data/fundamental/ml_preflight.json`). Hyperparameters fixed a priori - no tuning, no early stopping.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.weather_fetcher                # raw cache → parquet + manifest
docker compose --profile research run --rm bot-research python3 -m src.data.weather_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.benchmark_fetcher              # EXH9.DE / EXSA.DE / ^STOXX
docker compose --profile research run --rm bot-research python3 -m src.features.feature_store --leak-check  # panel + hourly table
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine --plumbing 3 --permutations 19 --shap-null 10
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine --power-check 5
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine            # THE real run → JSON + report
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_weather_benchmark_fetchers.py tests/test_feature_store.py tests/test_ml_alpha_engine.py
```

New data layers (both gitignored parquet + versioned manifest):
- `weather_fetcher`: the repository held no weather history (audit §4). Open-Meteo archive, `models=era5`,
  `daily=temperature_2m_mean` per **local** day of 14 registered metro points (DE_LU Rhine-Ruhr/Berlin/Munich, FR
  Paris/Lyon, ES Madrid/Barcelona, one point each for AT, BE, PT, IT_NORD, IT_CSUD, IT_SUD, FI; weights = metro
  population, never fitted), 2012-01-01 → 2026-09-23 (ERA5 lag), zone value only if every point is present;
  `available_from_utc` = local day end + 1 h, strict as-of. ERA5 is a reanalysis, not the d+1 vintage (limitation, §5).
  The cloud IP had exhausted the Open-Meteo quota; the raw cache was downloaded on the Mac (`--download-only`, 8 s pacing,
  429 handling: minutely/hourly wait, daily stop) and the parquet built from it.
- `benchmark_fetcher`: no index series existed. Yahoo has no `^SX6P` → sector = `EXH9.DE` (iShares STOXX Europe 600
  Utilities UCITS ETF, Xetra), market = `EXSA.DE` (STOXX Europe 600 ETF), both through the snapshot pipeline (split
  detection, exact total-return factor); `^STOXX` only as a check (daily return correlation with `EXSA.DE` 0.993, TR − PR
  ≈ 3.0 % p. a. = dividend yield).

Feature store (`src/features/feature_store.py`, 55 423 rows = 2 223 signal days 2018-01-02 → 2026-09-24 × live names,
37 features, 54 867 rows with a target):
- One clock: decision T 17:15 Europe/Berlin (15 min before the closing auction), entry = close T, exit = close of the next
  grid day. Every input carries its availability; a family enters a row only if its source is **strictly** earlier
  (`asof_strict`) and not older than its staleness limit (power: exactly delivery day T + 1; imbalance: day T; weather:
  ≤ 3 days; commodities: ≤ 5 days) - a missing day is NaN, never yesterday's value. Per-family source stamps
  (`src_<family>_utc`) are validated row by row (`FeatureLeakageError`).
- Look-ahead perturbation check (`--leak-check`): every input available at or after a cut is scrambled, the panel rebuilt;
  all rows decided before the cut must stay bit-identical. Real data, cuts 2021-03-10 14:00 and 2024-11-06 16:20 UTC:
  20 116 / 43 564 rows before the cut identical, 99.97 % / 100 % of later rows changed. (During development the check
  caught a bug of its own perturbation, which shifted every commodity price by 0.01 - fixed before the freeze.)
- Hourly zone table (1.1 m zone-hours): price, CSS/CDS (fuel strictly before the gate closure), Σ renewables actual /
  DA forecast of the imbalance zone, local-day temperature, each with its availability; `hourly_asof(t)` masks everything
  published at or after t.
- Features (registry `FEATURES`, sets FUND 27 / CTRL 11 / ALL 37, `exposure` in both):
  - weather anomaly: zone temperature − rolling 5-year climatology (same calendar window ± 7 days in each of the 5
    previous years - a plain trailing 365-day mean would only measure the season), last day / 5-day mean / HDD anomaly;
  - spark/dark spread compression & volatility: same-weekday z (8 weeks, sd floor 1 EUR/MWh) of power, CSS, CDS; CSS/|P|,
    CDS/|P|; bounded gas-vs-coal ratio (CSS − CDS)/(|CSS| + |CDS| + 1) (a raw CSS/CDS ratio explodes around zero);
    Garman-Klass volatility of the hourly spread profile in level form ½(H − L)² − (2 ln 2 − 1)(C − O)² over 20 delivery
    days (spreads can be negative - the log form is undefined; the fuel term is constant within a delivery day, so the
    intraday GK of CSS, CDS and power coincide - a test pins it) and close-to-close volatility of daily CSS, both / mean |P|;
  - cross-zone: home zone − registered reference neighbour (relative, 60-day z with sd floor - coupled zones such as ES/PT
    or the Italian zones are identical for weeks, an unfloored z reached |z| ≈ 3 900 in the first build), global
    DE_LU − FR z and ES − PT relative;
  - grid stress: Σ types (actual − DA forecast) in the windows 08-12 / 12-16 (validity and causal 60-day z of §4k),
    shortfall × gas marginal cost (TTF/0.50 + 0.375·EUA of T − 1) in kEUR/h, and −z_post × gas level / 250-day median;
    IT and FI have no imbalance layer (NaN, LightGBM treats missing natively);
  - commodities: roll-neutralised TTF / EUA / coal log returns (futures layer §4j), TTF realised vol and 250-day level z;
  - equity controls (CTRL): stock − sector log returns T − 1 / 5 / 20, overnight gap of T, GK volatility (log form)
    20 / 120, sector and market trends. No calendar features by design.
- Independent recomputation from the parquet files (own code): pw_zdow, y_sector, ttf_ret5, temp_anom_1d, eq_ret5_x,
  imb_z_post - identical (≤ 4e-15).

Study (`src/analysis/ml_alpha_engine.py`):
- Target `y_sector` = simple return close T → close T + 1 of the stock minus `EXH9.DE` (tradeable, total return);
  label 1{y > 0}; secondary `y_market` (vs. `EXSA.DE`, reported only).
- DEV = first 60 % of signal days (2018-01-02 → 2023-03-27, 1 323 days), embargo 20 grid days, HOLD = 2023-04-27 → 2026-09-24 (862 days). DEV: purged k-fold
  (k = 5, López de Prado §7.4: training rows whose label interval overlaps the test block are purged, 20 days after the
  block embargoed, training on both sides) and a purged group time-series split (5 folds, only earlier dates, gap 21).
  HOLD: expanding walk-forward in 4 blocks, gap 21 grid days. The verdict uses HOLD only; no random CV anywhere
  (AST-tested: no KFold/shuffle/early stopping in the module).
- Models (fixed): LightGBM regressor (L2 on the training fold's 1 %/99 % winsorised target) and classifier (400 trees,
  learning rate 0.02, 15 leaves, depth 4, min 300 rows per leaf, 70 % row/column bagging, λ 10); ridge baseline
  (median-imputed, winsorised, standardised, α 10). Each on FUND, CTRL, ALL.
- Inference: daily cross-sectional Spearman IC (≥ 8 names), SE = max(Newey-West 5, iid), Student-t (as §4k); pooled
  AUC / log-loss skill. Rotation null: the whole date × ticker target matrix is circularly shifted (≥ 60 days), keeping
  its cross-sectional and serial structure, and the full walk-forward refitted - 200 times (FUND/ALL × reg/clf).
- SHAP (DEV purged k-fold, ALL): TreeSHAP of every OOS row (`pred_contrib`), SHAP interaction values (`shap`, 500 rows per
  fold), dependence by decile; null importance from 50 rotated targets. A feature (pair) counts as informative only if
  its family-wise Westfall-Young max-statistic p < 5 % (importance normalised by its own null mean) - with 37 features
  (666 pairs) a marginal q95 rule flags ≈ 2 (≈ 33) by chance.
- Regimes: 8 pre-registered (R1 high spread vol & cold, R2 high vol & warm, R3 spark compression, R4 grid stress, R5/R6
  gas rally/crash, R7/R8 zone dislocation up/down; quantile thresholds = DEV quantiles) + R9 = the SHAP top fundamental
  interaction pair on DEV (tercile quadrant with the largest joint SHAP activity). Per regime × exposure group
  (integrated / renewables / networks): direction = sign of the DEV mean, HOLD signed hedged return (stock vs. ETF, one
  day), costs 35 + 10 + 15 bps (ETF leg) + FTT, BH over the family.
- Pre-registered verdicts on HOLD: V1 FUND regressor IC > 0, t ≥ 1.96, permutation p < 5 %, both halves > 0; V2 ALL − CTRL
  IC > 0 with t ≥ 1.96; V3 LightGBM − ridge (ALL) > 0 with t ≥ 1.96; V4 strategy view (ALL regressor, long top-3 / short
  bottom-3 daily, turnover costs + FTT) net > 0 and DSR ≥ 95 % (N = 11); V5 FUND classifier AUC > 0.5 with permutation
  p < 5 %; V6 a regime cell with p_BH < 5 %, t ≥ 1.96, net > 0, both halves > 0. **Modul A PASS ⇔ V1 ∧ V2 ∧ V4** - would
  only qualify a pre-registered forward paper trial (N ≥ 6), never a live signal or veto.
- Before the freeze (synthetic targets on the real features, `data/fundamental/ml_preflight.json`): plumbing (3 noise
  seeds, 19 rotations, 10 SHAP nulls) - 0 verdicts PASS, 0 informative features, 0 regime cells; power (HOLD, 5 seeds
  per effect, injected non-linear signal with row correlation 0 / 0.02 / 0.04 / 0.08) - V1 t-part in 0 / 0 / 40 / 100 %,
  recovered FUND IC 0.001 / 0.002 / 0.012 / 0.054.

Result of the single real run (code `f9b6fce`, spec unchanged; runtime 91 min; the first start was killed by a container
restart after the DEV/HOLD fits and 10/200 rotations, before any result was printed - rerun of the identical commit with
fixed seeds):
- **V1 / V5 fundamentals: nothing.** FUND regressor HOLD IC +0.0022 (t 0.24, p_perm 0.22, halves −0.015 / +0.019; 95 % CI
  ≈ [−0.016, +0.020]); FUND classifier AUC 0.5054 (p_perm 0.095) with negative log-loss skill (−0.19 %); ridge FUND
  −0.0066; all 18 DEV cells |t| ≤ 1.25.
- **V2: the little structure there is comes from the equity controls.** ALL +0.0137 (t 1.63), CTRL +0.0105 (t 1.31),
  ALL − CTRL +0.0031 (t 0.31), FUND − CTRL −0.0084. The rotation null gives ALL p 0.025 (classifier AUC p 0.040) - but that
  null is centred at −0.0035 (against zero t 1.63), neither is a registered verdict, and the increment over the controls
  is nil. **V3** LightGBM − ridge (ALL) +0.0127 (t 1.24): non-linearity not shown.
- **SHAP: 0 / 37 features and 0 / 666 pairs informative** (smallest FWER p 0.216, `sec_ret5`); the top contributions are
  sector/market trend, own GK volatility and `eua_ret20`; fundamental features only marginal (`eua_ret20` p 0.020,
  `pw_zdow` 0.039 - 3 marginal hits in 37, ≈ 1.9 expected under the null); strongest pair control × control
  (`eq_gk_vol20` × `sec_ret5`). The DEV-discovered regime R9 (`temp_anom_5d` high × `eua_ret20` low): nothing on HOLD.
- **V6 regimes: 0 / 27 cells**, smallest p_BH 0.804. The task example R1 (high spread vol + cold): integrated +2.2 bps
  (t 1.35), renewables −1.7, networks +4.6 against ≈ 60 bps + FTT per hedged trade; the largest points (R4 grid stress /
  R7, renewables, +42 / +39 bps) rest on 74 HOLD rows each, t ≤ 1.61, inconsistent halves, net negative.
- **V4: structurally out of reach at T+1.** ALL regressor top-3 / bottom-3: gross +1.56 bps per day, turnover 2.64, net
  −69.9 bps per day (Sharpe −9.3, DSR 0), break-even round trip −8 bps; a rough linear extrapolation needs IC ≈ 0.6 to
  cover ≈ 71 bps of daily turnover cost + FTT - daily re-ranking at 45 bps round trips is uneconomic for any model.
- Falsified, not merely underpowered: the CI excludes a fundamental IC > 0.020 (the power check detects IC ≈ 0.05 in 5/5
  seeds); smaller ICs are not excluded but economically irrelevant.
- Verdict: Modul A rejected as an exploratory dev measurement; no signal, veto (layers 1/2 included) or trial; no
  recalibration of hyperparameters, feature sets, horizon, regimes or costs on this material; the 200 + 50 null refits
  and every reported cell count as prior exploration. The feature store stays as infrastructure for future
  pre-registered hypotheses (longer horizon, forward test). Numbers re-computed with independent code (own split, IC and
  regime code: HOLD IC FUND / ALL identical to 8 decimals, strategy gross, R1 cell). After the run only the renderer
  changed (label of the MODUL_A row, reproduction command) - no number.

Tests: `tests/test_weather_benchmark_fetchers.py` (9), `tests/test_feature_store.py` (29), `tests/test_ml_alpha_engine.py`
(22), offline and synthetic (feature store on generated inputs of all 10 zones, 25 names and 2 benchmarks: dimensions,
source timing per family, delivery day T + 1, perturbation check + an injected leak it must catch, NaN contract - no
imbalance for IT/FI, missing days not carried, coal tail -, GK forms and CSS = power intraday GK, z windows and sd floor,
climatology from previous years only, targets and controls by hand, controls blind to the close of T, storage; ML:
purge / embargo / walk-forward gap / expanding, unpurged splits rejected, IC vs. scipy, AUC pairwise, SE rule, rotation,
max-statistic FWER, injected XOR effect recovered while ridge misses it, costs and taxes by hand, DEV-only regime
thresholds, verdict rule, end to end, synthetic targets blind to real returns; fetchers: ERA5 contract, 429 handling,
cache, DST availability, zone weights, total return across an ex-date, currency). Mutation-checked: 21 mutations
(exact-time as-of, control with the return of T, power staleness D = T, climatology with the current year, trailing /
same-weekday z including D, 5-day anomaly over gaps, post window with pre availability, target carried over a missing
print, GK vol including the bar of T, k-fold without purge / embargo, walk-forward gap off by one, HOLD training on the
future, regime thresholds from the full sample, tax on sales, rotation per ticker, no max statistic, regressor without
winsorising, V1 without halves, inflated t) each fail the suite. Full suite 549 passed.

### 4m. Chapter 2, module 1 - REMIT UMM scraper & grid shock metric (branch `feature/remit-umm-engine`)
**Status (2026-09-29): data + feature layer only.** No signal, veto or strategy uses it; no equity series has been
compared with it; `data/dsr_trial_log.json` unchanged. Motivation: paper §6.4 - unplanned outages are unscheduled,
firm-specific and not neutralised by hedging. Any event study on these messages is trial N ≥ 6 with its own frozen
specification and a forward test (paper §6.2).

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.remit_umm_scraper --once          # one poll, 10 zones
docker compose --profile research run --rm bot-research python3 -m src.data.remit_umm_scraper --loop --interval 300
docker compose --profile research run --rm bot-research python3 -m src.data.remit_umm_scraper --parse answer.zip  # offline
```
```python
from src.data.remit_umm_scraper import read_events_jsonl, default_event_log, events_to_frame
from src.features.event_metrics import grid_shock_frame, active_unavailability, default_load_reference
events = read_events_jsonl(default_event_log())
shocks = grid_shock_frame(events, default_load_reference(), basis="fetched")        # live: measured arrival time
state = active_unavailability(events, decision_time_utc, basis="fetched", load_reference=default_load_reference())
```

Source: ENTSO-E TP 15.1.A&B, document type A80 (A77 production units optional), `businessType` A54 (unplanned) by
default. The TP is a *secondary* publication of REMIT inside information (Reg. 543/2013 Art. 15(1): ≤ 1 h after the
change for units ≥ 100 MW); the IIP (e.g. EEX Transparency) can be earlier - TP vs. IIP latency is open.

Rules:
- Request: `documentType`, `biddingZone_domain`, `businessType`, `docStatus`, `periodStart/End` (event window ≤ 1 year),
  `periodStartUpdate/EndUpdate` (update window), `offset` (spelling as in entsoe-py 0.8.1). docStatus A05 / A09 / A13 is
  queried separately - no reliance on the API default. ≤ 200 documents per answer, offset 0 … 4 800; an overflowing
  window is halved (update axis first, down to 10 min). Transport as §4f (pacing, backoff, `Retry-After`, 401/403 fatal,
  token redacted); paging errors ("exceeds allowed limit") → `UmmPaginationError`.
- Payload: ZIP of `Unavailability_MarketDocument` XMLs (namespace `outagedocument:3:0`), a bare document or an
  acknowledgement ("No matching data" = empty). ZIP limits (2 000 members, 10 MB/member, 256 MB total); DOCTYPE/ENTITY
  declarations refused. A malformed document is rejected alone (logged, `report.rejected`), never the whole answer.
- Features per document × TimeSeries (`UmmEvent`): `timestamp_published` = `createdDateTime`; `event_status` new
  (A05, rev 1) / update (A05, rev > 1) / cancelled (A09) / withdrawn (A13); `plant_type` psrType → nuclear, gas, coal
  (B02/B03/B05), oil, hydro (B10-B12), wind, solar, … (`psr_type` keeps the detail, missing → `unknown`);
  `bidding_zone` EIC → key, German control areas / DE-LU / AT → `DE_AT_LU` before 2018-09-30 22:00 UTC, unknown EIC →
  `None`; `capacity_unavailable_mw` = peak of nominalP − available over the `Available_Period` profile (A03 variable
  blocks, A01 fixed blocks, calendar resolutions exact), NaN without nominalP; `expected_duration` = announced end −
  start (TimeSeries dates, else the document period).
- Poller: one watermark per (zone, status); query `[watermark − 30 min, now]` (first poll: 6 h), event window
  `[now − 7 d, now + 357 d]`; watermark advances only on success; dedupe by `mRID/series@revision` (memory 3 d);
  401/403 stops the loop (exit 4). Log: `data/remit/umm_events_A80.jsonl` (append + fsync; a truncated last line is
  skipped, corruption elsewhere raises; failed writes stay buffered); raw answers `data/remit/raw/<ZONE>/`.

Causal timing (open verification items, check on the first live run):
1. `fetched_at_utc` is the only *measured* availability time - live decisions use `basis="fetched"`.
2. For A44 the API sets `createdDateTime` to the request time. For outage documents this is **not yet verified**; an
   answer whose documents all share one `createdDateTime` within 120 s of the fetch is flagged
   (`publication_time_suspect`, logged as error); a document "published" > 5 min after its receipt is rejected.
3. Unverified whether the API serves every revision or only the latest: a backfill can miss first publications (later,
   never earlier - conservative); only the poller log is an event history.

Grid shock (`features/event_metrics.py`): `load_share = C_eff / L_z(τ)` with `C_eff` = 0 for cancelled / withdrawn;
`energy_share` = unavailable MWh on `[τ, τ + 168 h)` / (`L_z(τ)` · 168 h); `delta_capacity_mw` against the latest earlier
revision available no later than τ (revision 1 → previous 0; later revision without predecessor → NaN). `L_z(τ)`:
`TrailingLoadReference` (hourly actual load, `[τ − 365 d, τ)`, rows published before τ, coverage ≥ 90 %; research
standard) or the registered prior `REFERENCE_MEAN_LOAD_MW` (Ember 2024 demand / 8 784 h, 18 single-zone countries,
served only from 2026-09-29 on - never for historical events). Descriptive classes fixed before any return contact:
none 0 · minor < 1 % · moderate 1-3 % · major 3-10 % · extreme ≥ 10 %. 1 500 MW: AT 18.4 % (extreme), FR 2.8 %
(moderate). `active_unavailability(events, τ)`: latest revision per outage known strictly before τ, capacity from the
profile at τ, per zone (optionally × plant type). Not modelled: market coupling (AT ↔ DE_LU), interconnector headroom,
residual load, merit-order position.

Tests: `tests/test_remit_scraper.py` (109) with the official ENTSO-E A80 reference XML (gitlab.entsoe.eu, SHA-256
pinned, `tests/fixtures/remit/`) and live-shaped ZIP answers; `tests/test_event_metrics.py` (34). Mutation-checked: 14
mutations (active state with ≤ τ, trailing load ignoring publication time, prior served before registration, cancellation
as shortfall, predecessor visible only later, every A05 = new, DE-AT-LU split off by one, publication after receipt,
trough instead of peak shortfall, watermark advanced on failure, entity guard removed, A03 blocks to interval end, paging
after one page) - 13 fail the suite; the survivor (trailing window without upper bound) is equivalent because rows
published before their hour are rejected at construction. Full suite 692 passed (Python 3.12, pandas 3.0.6; new tests
also on pandas 2.2.3).

### 4n. Chapter 2, module 2 - plant-to-equity registry & exposure mapper (branch `feature/remit-umm-engine`)
**Status (2026-09-30): reference data + hypothesis layer only, frozen before any equity contact.** No price or return
is read (AST guard in the tests); `data/dsr_trial_log.json` unchanged. The event study that tests these hypotheses is a
later, separately registered trial (N ≥ 6, forward test; paper §6.2, §6.4). Registry `plants-v1-2026-09-30`
(SHA-256 `b2098a2a…9c59`), mapper `exposure-v1-2026-09-30` (SHA-256 `7c05f3a2…b441`) - both pinned in the tests; any
change is a new version, never an edit.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.plant_unit_master --verify   # offline
docker compose --profile research run --rm bot-research python3 -m src.data.plant_unit_master --fetch    # ENTSOE_API_KEY
docker compose --profile research run --rm bot-research python3 -m src.data.plant_unit_master --build    # raw → extract
```
```python
from src.data.remit_umm_scraper import read_events_jsonl, default_event_log
from src.features.event_metrics import grid_shock_frame, default_load_reference
from src.features.exposure_mapper import map_grid_shocks
from src.data.plant_ownership_registry import mapping_table, controlling_ticker, get_plant
events = read_events_jsonl(default_event_log())
hypotheses = map_grid_shocks(events, grid_shock_frame(events, default_load_reference(), basis="fetched"),
                             basis="fetched")          # one row per (message, ticker, role); unmapped messages kept
```

**Unit master (`src/data/plant_unit_master.py`, ground truth for every EIC).** ENTSO-E TP A95/B11 (production units
with nested generation units; implementation dates 2015-01-01, 2018-01-01, 2021-01-01, 2024-01-01, 2026-09-01) and
A71/A33 (installed capacity per production unit and calendar year 2015-2026; its `inBiddingZone_Domain` gives the zone
of each year) for 19 zone EICs: DE_LU, DE_AT_LU, AT, FR, BE, ES, PT, FI, the seven Italian zones and the four Italian
production poles (BRNN, ROSN, FOGN, PRGP). 323 queries → 275 answers + 48 "No matching data"; extract (versioned,
vintage 2026-09-29): 2 274 production units, 2 331 generation units, 0 production-unit EIC check failures (8 generation
units carry a TSO code that fails the check character - none is used), 217 rows with kW reported as MW (> 10 000 → ÷
1 000, flagged). `manifest.json` holds the SHA-256 of every raw answer and both CSVs; raw answers (gitignored) under
`data/remit/unit_master_raw/<ZONE>/`, so a rebuild needs no token.

**Registry (`src/data/plant_ownership_registry.py`, generated from a curated specification + the extract).**
- Scope: dispatchable technologies (nuclear, lignite, hard coal, gas, oil, coal-derived gas, pumped storage, reservoir
  hydro; run-of-river only where ENTSO-E types a > 500 MW site so) in DE_LU, AT, FR, BE, ES, PT, FI and every Italian
  zone. Site capacity = max over 2015-2026 of the concurrently registered positive A71 capacity (pumping side not
  counted, Italian 2022 re-registrations counted once), strictly > 500 MW. 27 production units ≥ 500 MW (or at such a
  site) are excluded with a written reason (`EXCLUDED_UNITS`, e.g. exactly 500 MW, A71 far below A95 nominal).
- Content: 232 plant records (ownership-homogeneous groups of production units), 448 production units, 1 092 EICs
  (production + generation units), each checked against the extract and the check character. Technology per unit from
  the psrType; 5 documented overrides where the psrType is only a noise code (B09/B20 at gas-only Italian sites,
  Fusina) (`UNIT_TECHNOLOGY_OVERRIDES`). By technology: gas 90, hard coal 42, nuclear 40, pumped storage 22, reservoir
  10, mixed thermal 10, lignite 9, oil 5, coal gas 3, run-of-river 1. Confidence: 153 high, 78 medium, 1 low.
- Ownership, point in time: stakes half-open `[valid_from, valid_to)` at 00:00 UTC per owner entity; entity → ticker
  links (self / subsidiary / joint venture / associate / parent) with their own dates; look-through only for holdings
  ≥ 25 %; drawing rights (French nuclear, Vianden, GKM/Schluchsee halves) take precedence over equity; generation-unit
  overrides (Walsum 10, Irsching 4/5); grid-reserve periods; closures. Uncertain dates carry a precision (month 31 d,
  quarter 92 d, year 366 d) per boundary → the mapper sees `ambiguous_tickers` inside that window. Encoded chains
  include E.ON → Uniper → Fortum (2016-2022, nationalised 2022-12-21), the E.ON/RWE asset swap (2019-09-30), the
  Doel 3/4 and Tihange 2/3 records → 50 % Engie JV with the Belgian state (2025-03-14), Endesa (70.1 % Enel), Edipower
  (A2A 79.5 % → 100 %), Nuclenor (Trillo split 2020-07-31), Trustenergy (Pego; Engie 50 % → 100 % on 2024-11-18).
- Coverage of the 25 EUR names: 14 own registered plants (ENEL 33, EOAN 26, ENGI 17, FORTUM 17, ELE 17, RWE 16,
  IBE 16, NTGY 16, EDP 12, A2A 9, VER 4, EVN 3, IRE 2, HER 1); 11 have a written `NO_PLANT_TICKERS` reason (TSOs /
  gas networks: TRN, SRG, RED, ENG, ELI, RENE, IG; renewables only: EDPR, SLR; no station > 500 MW: ACE, ERG).
- API: `resolve_unit(unit_eic, production_unit_eic)` (generation unit first), `ticker_exposures`, `controlling_ticker`
  (largest direct exposure, majority ≥ 50 %, parent look-through never controls), `zone_at` (DE_AT_LU before
  2018-09-30 22:00 UTC, Italian poles as registered), `producing_capacity_mw`, `mapping_table`, `registry_sha256`.
  `_validate_registry` runs at import (share sums ≤ 1 per kind and time, known owners/precisions, valid EICs, universe
  coverage).

**Exposure mapper (`src/features/exposure_mapper.py`).** Input = one REMIT message and its grid shock
`ΔMW = GridShock.delta_capacity_mw` (§4m: capacity of this revision minus the latest earlier revision known at τ).
Eligible: business type A54, status new/update, ΔMW > 0, unit resolvable in the registry. For each eligible message:
- DIRECT VICTIM - every universe ticker with exposure `s` to the plant at τ: direction −1, `weight = s`,
  `attributable_mw = s · ΔMW`.
- INDIRECT BENEFICIARY - every other universe ticker with producing flexible capacity (gas, pumped storage, reservoir)
  in the same zone at τ (the event plant excluded): direction +1, `attributable_mw` = share-weighted flexible MW,
  `weight` = that / all registered producing flexible MW of the zone (listed or not).
- A victim is never a beneficiary of the same message (`victim_excluded:<ticker>`); weights are exposures, not a
  partition (Enel and Endesa both carry the same MW; without parent-only exposures they sum to ≤ 1 - tested).
- Fail-safes: uncertain ownership boundary → no hypothesis, `ambiguous_ownership:<ticker>`; message zone missing →
  registry zone, `zone_from_registry`; disagreement → `zone_mismatch` (message wins); plant closed or in reserve at τ
  → `plant_not_producing_at_tau`; no universe owner → `no_universe_owner`; a registry with another hash → refusal.

Tests: `tests/test_plant_ownership_registry.py` (90: frozen hash, mutations, no date after 2026-09-30, AST guard, every
EIC real and attribute-matching, zone history vs. A71, independent site-capacity recomputation, completeness of all
> 500 MW units, 25 tickers against real EICs, 22 controlling-ticker anchors, ownership chains, validation guards),
`tests/test_exposure_mapper.py` (47: frozen SPEC + registry coupling, eligibility, independent recomputation of victims
and beneficiaries, DE_AT_LU split to the minute, ambiguity, reserve, GU override, invariants over all 232 plants at 4
dates, end-to-end with `grid_shock_frame` revisions), `tests/test_plant_unit_master.py` (55: check character, synthetic
A95/A71, kW quirk, transport + token redaction, fetch/build/verify round trip, tamper detection). Full suite
884 passed (Python 3.12).

### 4o. Chapter 2, module 3 - REMIT intraday event study = registered trial N = 6 (branch `feature/remit-umm-engine`)
**Status (2026-09-30): run once - FAIL; trial #6 consumed and locked (`TRIAL_CONSUMED`).** Report
`docs/REMIT_EVENT_STUDY_RESULTS.md`, JSON `data/fundamental/remit_event_study_summary.json`. Specification
`remit-event-v1-2026-09-30` (SHA-256 `8953a0fd…772fa`, pinned in the module and in `tests/test_remit_event_study.py`)
committed in `bf4226d` before the first contact with real returns; run on `6c70ad3`; registered **before** the result
was printed. Before that only synthetic prices on the real bar timestamps (`--plumbing 30`: t mean 0.03, sd 1.00,
1 of 30 with |t| > 1.96, 0 PASS).

Trial log: the repository copy of `data/dsr_trial_log.json` is stale (2 entries; server N = 5). Decided 2026-09-30 to
register locally with `--stale-local-log` (accepts only *fewer* than 5 entries): local position 3, `trial_number` 6,
DSR with N = 6, transfer note in description and metrics. **Open (server): append the entry in
`data/fundamental/remit_trial6_log_entry.json` verbatim to the server log (N = 5 → 6).** The local log copy is not
committed (never commit a log with fewer entries over the server log). Next trial of any hypothesis: N = 7.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.remit_backfill --fetch --time-budget 170   # resumable
docker compose --profile research run --rm bot-research python3 -m src.data.remit_backfill --merge --audit
docker compose --profile research run --rm bot-research python3 -m src.data.zonal_load_fetcher --fetch --build
docker compose --profile research run --rm bot-research python3 -m src.analysis.remit_event_study              # pre-flight: exit 8 (consumed)
docker compose --profile research run --rm bot-research python3 -m src.analysis.remit_event_study --plumbing 30
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_remit_event_study.py tests/test_remit_backfill.py tests/test_zonal_load_fetcher.py
```

Data layer built for the study (no return contact):
- `src/data/remit_backfill.py`: TP backfill A80 / businessType A54, 14 zones (DE_LU, AT, FR, BE, ES, PT, FI, the seven
  Italian zones) × docStatus A05 / A09 / A13 × event windows 2024-06-01 → 2027-01-01 (126 resumable chunks, raw cache,
  merged log de-duplicated by event id, SHA-256 in the manifest). Vintage 2026-09-30: 34 833 messages (10 801 new,
  14 530 update, 9 502 withdrawn). `data/remit/` is gitignored and not reproducible from the API - back it up.
- `src/data/zonal_load_fetcher.py`: ENTSO-E A65 actual total load, same 14 zones, 2023-09-01 → 2026-09-28, complete-hour
  grid, `published_utc` = hour end + 1 h (Art. 6(1)(a)) → `TrailingLoadReference` (365 d, coverage ≥ 90 %). Mean load
  e.g. DE_LU 53.6 GW, FR 49.1 GW, ES 27.0 GW, IT_NORD 17.9 GW.
- Answers to the open items of §4m (probe and audit 2026-09-30): (2) the historical API serves **only the latest
  revision** of each outage; (1) `createdDateTime` is **not** the publication time for outages whose latest version
  predates the TP migration - batch re-stamps on 2025-10-07 (11 819 messages, 99.8 % > 30 days after the outage start),
  2025-10-08 (8 233) and 2025-11-10 (1 379, median lag 442 h). From 2025-11-11 the stamps behave like real-time
  publications (monthly median lag 1.0-2.9 h after the outage start). The TP history of 2024-09 → 2025-11 (13 of the 24
  months of the Yahoo 1h window) has no usable publication time.

Design (all fixed in `SPEC`, module docstring): A54 revision 1 (ΔMW = announced capacity); credible stamp (≥ 2025-11-11,
no batch day); freshness −168 h ≤ published − outage start ≤ +4 h; ΔMW / L_z(τ) > 0.5 %; τ Mon-Fri 09:00-17:30
Europe/Berlin; exposure mapper v1 (victim −1, beneficiary +1); 11 names with 1h bars; entry = open of the first full
60-min bar starting ≥ τ + 5 min; exits = entry-bar close and official close (primary); AR = r − β·r_m vs. EURO STOXX 50
(β from 60 prior sessions, [0, 2]); basket ½ long − ½ short (single leg = full notional); 5 bps per execution = 10 bps
round trip, FTT 0 (intraday); t = Newey-West on day means; strategy = mean net basket per event day, 0 otherwise, DSR N = 6.
PASS ⇔ gross day-mean > 0 with t ≥ 1.96, net > 0, both legs > 0, both sub-periods > 0, DSR ≥ 95 %, ≥ 50 event days.

Funnel: 10 801 A54 first revisions → 3 990 with a credible stamp → 2 944 fresh → 2 040 above 0.5 % of zonal load → 966 in
trading hours → 536 on a registered plant (430 on units < 500 MW sites) → 454 with a priced hypothesis → **361 events on
137 trading days** (972 priced legs; 187 legs without a full entry bar, 60 without a session). Entry 12 / 37 / 57 min
after τ (p10 / p50 / p90). Zones: IT 197, ES/PT 111, DE_LU/FR/BE/FI 53 events.

Result of the single real run (bps, abnormal; t on day means):

| Cell | Events / days | Mean per event | Mean per day | t (NW) | Pre-registered |
|---|---|---|---|---|---|
| **Basket entry → close (primary, gross)** | 361 / 137 | **−0.1** | **−4.8** (95 % CI [−11.9, +2.3]) | −1.33 | > 0, t ≥ 1.96 ❌ |
| Net (10 bps RT) | 361 / 137 | −10.1 | −14.8 | −4.10 | > 0 ❌ |
| Victim leg (short) | 226 / 104 | +3.6 | −7.7 | −1.22 | > 0 ❌ |
| Beneficiary leg (long) | 320 / 129 | −5.9 | −5.2 | −0.85 | > 0 ❌ |
| Sub-periods H1 / H2 | 128 / 233 events | −2.3 / +1.1 | −1.6 / −7.7 | −0.30 / −1.57 | both > 0 ❌ |
| Entry → entry-bar close (1 h) | 361 / 137 | +1.9 | −0.6 | −0.36 | report only |
| Strategy (223 sessions) | Sharpe **−3.89** (−1.28 before costs), total −18.5 %, max DD −19.1 % | | | | DSR (N = 6) **0.000** ❌ |

Report-only cells (BH over 19): CAR path +1 h … +8 h between −0.6 and −6.2 bps/day (t ≥ −1.94); placebo (bar before τ)
+0.4 (t 0.14); publication gap (close of the last bar before τ → entry) **+2.9 (t 1.98, p_BH 0.28)**; unhedged −4.5;
both-leg events −5.7 (t −1.90); shocks 0.5-1 / 1-3 / ≥ 3 %: −2.3 / −3.4 / +3.9; zones IT −2.4, IBERIA −8.0 (t −2.81,
p_BH 0.09, wrong sign), CENTRAL +16.9 (53 events, t 1.09). No cell survives BH. Numbers re-computed with independent
code (pandas lookups, own β): all 361 baskets identical to < 1e-6 bps, t and Sharpe to 4 decimals.

Reading (senior-quant view):
- Falsified for the tested population, not underpowered: the 95 % CI of the primary day mean ([−11.9, +2.3] bps)
  excludes every gross effect that pays the 10 bps round trip - let alone the 45 bps project reference. The break-even
  round-trip cost is −0.1 bps. Neither leg carries the hypothesis, and the sign is not even stable across sub-periods.
- No impulse after the TP stamp: the first hour after entry is flat (−0.6 bps/day), the path drifts slightly negative.
- The one nominally positive cell is the **publication gap** before the entry (+2.9 bps/day, not BH-significant) - the
  timing pattern of §5.2 again: whatever reaction exists happens around or before the TP stamp (the IIP disclosure is
  earlier), and it is an order of magnitude below the cost.
- Largest point estimates are small subsets (CENTRAL +16.9, ≥ 3 % shocks +3.9) with |t| ≈ 1; reading them as a signal
  would be exactly the multiple-testing illusion the protocol exists to stop.

Scope - what this trial does **not** falsify (threats to validity):
1. Selection by future revisions: the TP backfill serves only the latest version, so only outages never updated or
   withdrawn afterwards enter (in the regime: 3 990 such first revisions vs. 5 323 outages whose latest version is an
   update and 4 075 withdrawn/cancelled ≈ 30 % of outages). Extended outages - plausibly the bigger news - are missing.
   Only the live poller log (§4m) holds the first publication of every outage.
2. Secondary publication and bar resolution: τ is the TP stamp, the entry comes 12-57 min later on the 1h grid; reactions
   to the IIP message within minutes are out of reach (paper §6.3 T2).
3. Price coverage: 11 of 25 names (NTGY, A2A, IRE, HER, EVN, EOAN have no 1h bars: 570 unpriced beneficiary and 16
   unpriced victim hypotheses).
4. 10.5 months, one regime (Nov 2025 → Sep 2026); 2024-09 → 2025-11 unusable (re-stamps).

Closure: the historical REMIT intraday hypothesis on TP stamps and 1h bars is **closed** - no re-run of trial #6 with
other thresholds, exits, filters or windows (locked by `TRIAL_CONSUMED`, the summary file and the log entry). A new,
separately registered trial (N ≥ 7) would need what this one could not have: the live poller log (every first
revision, measured `fetched_at_utc`), IIP timestamps and sub-hourly prices, as a forward test (paper §6.2, §6.4).

Tests: `tests/test_remit_event_study.py` (80: frozen hash + rule changes, invalid specs, funnel steps incl. batch days,
freshness bounds, strict 0.5 % threshold, publication-time load, Berlin hours/DST, mapper roles, entry grid incl. hh:55 /
no 09:00 bar / half bar, official close incl. closing auction, look-ahead invariance, causal β, index timing, basket
arithmetic, day clustering, DSR N = 6, injected impulse PASS / no effect / pre-τ move / one leg / below cost / too few
days, trial protocol incl. stale-log flag, failed registration, consumed lock), `tests/test_remit_backfill.py` (6),
`tests/test_zonal_load_fetcher.py` (9). Mutation-checked: 21 study mutations (latency, half bar, entry bar containing τ,
close exit on the last 1h bar, unlagged β, ≥ 0.5 %, ≤ 17:30, weekends, no day clustering, short sign, no cost, regime,
freshness bound, trial count, outputs before registration, index before t, no zero-fill, leg weights, consumed summary,
leg criterion, stale-flag guard) - all killed. Full suite 979 passed (Python 3.12, pandas 3.0.6).

### 4p. Alt-data module 2 - AGSI+ storage × ECMWF/GFS forecast delta on TTF = registered trial N = 7 (branch `feature/agsi-weather-delta-engine`)
**Status (2026-09-30): run once - FAIL; trial #7 consumed and locked (`TRIAL_CONSUMED`).** Report
`docs/AGSI_WEATHER_RESULTS.md`, JSON `data/fundamental/agsi_weather_summary.json`. Specification `agsi-weather-v1-2026-09-30`
(SHA-256 `8fe18d39…ba0260`, pinned in the module and in `tests/test_agsi_weather_engine.py`) committed in `08fd4f7`, data
layers verified and frozen in `d32bc66` - both before the first contact with real TTF returns; run on `d32bc66`, registered
**before** the result was printed. Before that only synthetic TTF prices on the real grid and the real signals.

Trial log: the repository copy is stale (3 entries: #1, #2, #6; server N = 6 once the entry of #6 is transferred).
Registered locally with `--stale-local-log` (local position 4, `trial_number` 7, DSR with N = 7, transfer note).
**Open (server): append `data/fundamental/agsi_weather_trial7_log_entry.json` verbatim to the server log (N = 6 → 7)**,
after the entry of trial #6. The local log copy is not committed. Next trial of any hypothesis: N = 8.

```bash
AGSI_API_KEY=… python3 -m src.data.agsi_fetcher                          # AGSI+ DE/NL/FR/IT → raw cache → parquet
python3 -m src.data.agsi_fetcher --verify
python3 -m src.data.weather_forecast_delta --download-only --time-budget 160   # resumable, 6 API calls per run
python3 -m src.data.weather_forecast_delta --build && python3 -m src.data.weather_forecast_delta --verify
python3 -m src.analysis.weather_storage_alpha --stale-local-log          # pre-flight: exit 8 (consumed)
python3 -m src.analysis.weather_storage_alpha --plumbing 30              # synthetic TTF only
python3 -m src.analysis.weather_storage_alpha --power-check 20           # injected effects, synthetic TTF only
python3 -m pytest -q tests/test_agsi_weather_engine.py
# forward test (daily after 10:00 UTC): same code paths, the raw caches are the vintage
python3 -m src.data.weather_forecast_delta --snapshot && AGSI_API_KEY=… python3 -m src.data.agsi_fetcher --update
```

Data layers (no price contact):
- `src/data/weather_forecast_delta.py` - Open-Meteo **Single Runs API** (archived complete model runs). Finding before any
  design choice: the Previous Runs API stops at `_previous_day7`, so the lead-8 value F_{t−1}(t+7) exists only in the
  single-run archive - ECMWF IFS HRES 9 km from 2024-03-14, every other model (GFS) only from 2026-04-02; `daily`
  aggregates are refused for 00 UTC runs outside UTC → hourly UTC values, complete Europe/Berlin days aggregated locally
  (23/24/25 h, never a partial day). Points (registered before any price contact): Rhine-Ruhr, Berlin, London, Amsterdam,
  Paris, Brussels; country weights = 2024 gas consumption (DE 78, GB 63, NL 32, FR 31, BE 14 bcm), within-country metro
  population. Δ_t = F_t(t+7) − F_{t−1}(t+7) (same valid day, leads 7 and 8) for temperature and 100 m wind;
  `run_available_utc` = init + 10 h. Raw answers gzip-cached per run, failure ledger for runs the archive does not hold.
  Vintage 2026-09-30: ECMWF 927/931 runs (2025-08-05/06/08/09 not archived → Δ NaN on 8 days), GFS 181/182 (2026-06-11).
  Δ (ECMWF) sd 2.08 °C, |Δ| > 2 °C on 28 % of days (12.9 % colder, 15.4 % warmer), similar in every month; **ECMWF vs.
  GFS Δ correlation 0.07 on 175 common days (2026-04 → 09), same sign on 56 %** - the day-7/8 run-to-run jump of a
  deterministic run is largely model-specific.
- `src/data/agsi_fetcher.py` - AGSI+ REST API (`x-key` header from `AGSI_API_KEY`, never stored or logged; a transient
  `"Try/Catch error"` payload for a valid key is retried), DE/NL/FR/IT, yearly chunks × pages, 2014-01-01 → 2026-09-28
  (4 654 days per country, 0 missing). EU4 = Σ storage / Σ WGV (all four countries required); STI = fill − mean of the
  same calendar day in the five previous years (29 Feb → 28 Feb where needed), from 2019-01-01; `available_from_utc` =
  gas day + 1 d 23:00 CET/CEST (the 23:00 update run). The API serves the latest revision only; `updatedAt` lies after the
  first publication for most records (platform reprocessing) - no first-release vintage is recoverable.

Design (all fixed in `SPEC`, module docstring): decision τ_t = trading day t 16:30 Europe/Brussels (before the ICE Endex
settlement window); Δ of the ECMWF 00 UTC runs t and t−1 (available ≈ 10:00 UTC), STI of the latest gas day published
before τ (always t−2); LONG ⇔ Δ < −2 °C ∧ STI < 0, SHORT ⇔ Δ > +2 °C ∧ STI > 0; entry at the TTF settlement of t
(trade-at-settlement), **ladder** exits at the settlements of T+2 / T+3 / T+5 (⅓ each = primary cell), roll-neutralised
TTF front month (§4j); costs per sleeve round trip 5 bps + 2 × 1.25 EUR per 730-MWh lot (+ one round trip per roll); SE =
max(Newey-West 5, iid) on date-ordered events; strategy book 3 units, ≤ 3 concurrent events, DSR N = 7. PASS ⇔ (a) gross
> 0 with t ≥ 1.96, (b) net > 0, (c) long and short > 0, (d) both sub-periods > 0, (e) excess over the storage-regime
baseline > 0, (f) DSR ≥ 95 %, (g) ≥ 30 events, ≥ 10 per side. Report-only cells BH-adjusted.

Before the freeze (synthetic GBM TTF, daily σ 3 %, real grid and real signals): plumbing 30 seeds - t mean 0.29, sd 0.95,
1/30 |t| ≥ 1.96, 0 PASS; power 20 seeds per injected drift on T+1…T+5 - 25 bps/day: t ≥ 1.96 in 60 %, PASS 5 %;
50 bps/day (ladder ≈ +170 bps): 100 % / 75 %; 100 bps/day: 100 % / 100 %.

Funnel (no prices): 629 TTF grid days 2024-03-15 → 2026-09-25, 621 with Δ, 629 with STI; Δ cold 78, warm 93; STI < 0 on
462, > 0 on 167 days - **STI > 0 only until 2024Q4, STI < 0 on every day from 2025-01**; 58 long + 19 short = 77 events
(all shorts in 2024, longs 6 in 2024 and 52 in 2025-26), max 3 concurrently open (0 skipped).

Result of the single real run (bps of notional, trade direction; t = max(NW, iid)):

| Cell | n | Mean | t | 95 % CI | Pre-registered |
|---|---|---|---|---|---|
| **Ladder T+2/3/5 gross (primary)** | 77 | **+14.6** | **0.19** | [−135.5, +164.7] | > 0, t ≥ 1.96 ❌ |
| Ladder net (≈ 5.9 bps per sleeve + roll) | 77 | +7.2 | 0.09 | [−142.9, +157.4] | > 0 ✅ |
| Long events | 58 | +99.9 | 1.37 | [−42.8, +242.7] | > 0 ✅ |
| Short events | 19 | **−245.9** | −1.96 | [−491.5, −0.4] | > 0 ❌ (wrong sign) |
| Sub-period H1 / H2 | 41 / 36 | −107.6 / +153.7 | −1.02 / 1.67 | | both > 0 ❌ |
| Excess over storage regime | 77 | +22.3 | 0.32 | [−113.6, +158.1] | > 0 ✅ |
| Strategy book | 629 days | Sharpe **0.07** (gross 0.14), total +0.41 %, max DD −21.3 % | | | DSR (N = 7) **0.100** ❌ |

Report-only (BH over 15, smallest p_BH 0.58): horizons T+2 / T+3 / T+5 +20.3 / −12.2 / +35.7 (|t| ≤ 0.34); day-0
reaction settlement t−1 → t −16.6 (t −0.48); placebo t−3 → t−1 +33.3 (t 0.64); **Δ only (no storage filter, 169 events)
−4.4 (t −0.11, CI [−86, +77])**; regime baselines long on all STI < 0 days +27.9 (t 0.60), short on all STI > 0 days
−116.4 (t −2.08, p_BH 0.58); heating season Oct-Mar (35) −25.7 (t −0.20); thresholds ±1.5 °C (109) +13.0 (t 0.22), ±3 °C
(38) +33.5 (t 0.37); GFS agrees in sign (7) −227.7; gas-exposed utilities (CSS earners, 76) raw +13.7 (t 0.82), vs.
EXH9.DE +3.7 (t 0.51). Break-even spread +10.8 bps per sleeve (roll share 24 %); net at 0 / 2 / 10 / 25 bps spread +13.5 /
+11.0 / +1.0 / −17.6. Every headline number re-computed with independent code straight from the parquet files (own
signal, return and HAC code): 77 events (58 / 19), ladder +14.588 bps (t 0.191), long +99.931 (t 1.372), short −245.932
(t −1.963), T+2/3/5 identical to 3 decimals.

Reading (senior-quant view):
- **FAIL on the binding criteria (a, c, d, f).** By the taxonomy of the paper (§3.7) the primary cell is *not proven*
  rather than falsified (point estimate +14.6 bps > 0, CI ±150 bps), but the power check bounds it: a drift of 50 bps/day
  (ladder ≈ +170 bps) would have passed in 75 % of synthetic runs and lies at the upper edge of the realised CI.
- **The weather component carries nothing.** Without the storage filter the forecast shift earns −4.4 bps (t −0.11) on
  169 events; the heating-season subset (where a temperature shift should matter most) is −25.7 bps; tighter or looser
  thresholds change nothing. The day-0 reaction on the run's own day is nil as well (−16.6 bps) - consistent with the
  data finding that deterministic day-7/8 run-to-run jumps are largely model noise (ECMWF vs. GFS Δ correlation 0.07):
  gas traders weight ensemble means, not one run's lead-8 → lead-7 revision (reading, not measured).
- **The storage filter sets the direction for whole years - it is a regime/trend bet, not a weather signal.** STI > 0
  (short) exists only in 2024, when TTF rose (shorting on *every* STI > 0 day loses −116 bps per ladder); STI < 0 (long)
  covers 2025-26. The long/short and H1/H2 splits are the same split. The excess over the regime baseline (+22.3 bps,
  t 0.32) is the only part the weather shift could claim - and it is zero within noise. The long side's +99.9 bps
  (t 1.37) must not be read as a "long-only" edge: it is one sign of a post-hoc split of 77 events in one regime.
- Costs are not the problem (≈ 6 bps per sleeve, break-even 10.8 bps): there is no gross effect to pay them.
- Gas-exposed utilities show nothing either (+3.7 bps vs. the sector ETF), in line with §5.1 (hedged generation).

Scope - what this trial does **not** falsify: ensemble-based signals (ECMWF ENS / AIFS mean HDD shifts over the whole
week 2 instead of one deterministic day), the 12 UTC runs and intraday TTF reactions at the run release times (tick data),
storage *surprises* (actual injection vs. expected) instead of the level-vs-5-year-norm regime, and other years/regimes
(single-run archive from 2024-03 only; 2.5 years, one storage regime switch). Any of these is a new registration
(N ≥ 8) with a forward test - the live snapshot commands above build its data from today on.

Closure: the historical hypothesis "ECMWF T+7 run-to-run shift × EU4 storage tightness → TTF drift over T+2…T+5" is
**closed** - no re-run of trial #7 with other thresholds, horizons, weights, zones or filters (locked by `TRIAL_CONSUMED`,
the summary file and the log entry).

Tests: `tests/test_agsi_weather_engine.py` (36, offline and synthetic: frozen hash, registered weights, AST guard that the
data layers never import a price module, AGSI key only from the environment / only in the header / never cached or
logged, auth vs. transient error payloads, paging + resumable cache, parser contract, DST-aware publication, capacity-
weighted EU4, seasonal mean from the five previous years only, strict as-of with staleness; single-run parser contract,
complete local days across DST, NW-Europe weights by hand, Δ = same valid day of two consecutive runs and invariant to
later runs, Δ never used before its availability, quota / refused runs / truncated answers / time budget; strict signal
rule, τ and gas day t−2, look-ahead invariance, causality violations refused, returns / roll / costs / ladder by hand,
strategy book = event PnL and cap, SE ≥ iid, injected effect PASS / null FAIL, regime drift absorbed by the baseline,
injection starts after the entry settlement, trial protocol: pre-flight only, registration before output, server entry,
failed registration, trial count and stale flag, unfrozen spec, consumed lock, synthetic runs never register). Mutation-
checked: 23 targeted mutations (as-of incl. exact time, seasonal mean incl. current year, publication 19:30, aggregate by
mean, key in params, no staleness, Δ over different valid days, Δ before availability, partial days, run available at
init, quota swallowed, non-strict rule, entry-day change booked, roll cost off, one commission fill, timing check off,
no cap, NW-only SE, no regime baseline, stale flag accepting more, injection on the signal day, settlement check off,
seasonal mean with gaps) - 22 killed, the survivor is equivalent (NaN propagates through the mean). Full suite 1015
passed (Python 3.12.14, pandas 3.0.6).

### 4q. Alt-data module 3 - AIS LNG ship tracker & terminal arrival engine (branch `feature/ais-lng-tracker`)
**Status (2026-10-01): data + feature layer only, frozen before any contact with prices or returns.** No signal, veto or
strategy uses it; no price or return series has been compared with it (AST guard in the tests); `data/dsr_trial_log.json`
unchanged. Specification `ais-lng-v1-2026-10-01` (SHA-256 `fd271b02…a72651f`) embeds the terminal registry
`lng-terminals-v1-2026-10-01` (`b58817c7…416e98a`) and the recording filter `ais-ingest-v1-2026-10-01`
(`971dfdd3…899375e`) - all three pinned in `tests/test_ais_lng_tracker.py`; the detector refuses to run if the registry or
the filter no longer match (fail-closed). A study that lays the metric against TTF or equity returns is a later,
separately registered trial (**N = 8**, own specification, forward test - paper §6.2).

```bash
AISSTREAM_API_KEY=… python3 -m src.data.ais_ship_tracker --stream          # live recorder (approach + follow-up streams)
docker compose --profile ais up -d bot-ais-recorder                         # same, 24/7 (needs AISSTREAM_API_KEY in .env)
python3 -m src.data.ais_ship_tracker --subscription                         # approach boxes, key redacted
python3 -m src.data.ais_ship_tracker --replay-nmea extract.nmea --record-dir data/ais/replay   # purchased history
python3 -m src.data.ais_ship_tracker --stats
python3 -m src.features.lng_supply_metrics --detect                         # record log → events + visit ledger
python3 -m src.features.lng_supply_metrics --verify-spec                    # exit 5 if the freeze is broken
python3 -m pytest -q tests/test_ais_lng_tracker.py
```
```python
from src.data.ais_ship_tracker import read_records
from src.features.lng_supply_metrics import detect_events, supply_injection_asof, visit_quality_report
result = detect_events(read_records(), until=now_utc)
flow = supply_injection_asof(result.events, decision_times_utc, window=pd.Timedelta(days=1), key="country")
```

Terminal registry (`src/data/lng_terminal_registry.py`, researched 2026-09-30: OpenStreetMap berth outlines, operator
marine manuals / Milford Haven port guidelines, Global Energy Monitor, live AIS positions of the moored FSRUs):

| Terminal | Country | Type | Berth geofences (radius 500 m; South Hook 600 m) | Confidence |
|---|---|---|---|---|
| Gate, Rotterdam | NL | onshore | jetty 1, jetty 2 (Nijlhaven), jetty 3 small-scale (Yukonhaven, estimated) | high / high / **low** |
| EemsEnergyTerminal | NL | FSRU ×2 | *Eemshaven LNG*, *Energos Igloo* (Wilhelminahaven north quay) | high |
| Wilhelmshaven 1 / 2 | DE | FSRU | *Höegh Esperanza* / *Excelsior* (1.7 km apart, disc edges 715 m) | high |
| Brunsbüttel | DE | FSRU | *Höegh Gannet* (Elbehafen; Jetty West under construction) | high |
| Stade | DE | FSRU | *Energos Force* (AVG jetty; on berth since 2026-09, commissioning) | high |
| Dunkerque LNG | FR | onshore | unloading platform (OSM only) | **medium** |
| Montoir-de-Bretagne | FR | onshore | NE and SW jetties (Loire) | medium-high |
| Zeebrugge | BE | onshore | East (Q-Max) and West jetties | medium-high |
| Grain LNG | GB | onshore | jetties 8 and 10 (Medway) | medium-high |
| Dragon LNG / South Hook | GB | onshore | Dragon berth / South Hook berths 1-2 (5.7 km apart, both Milford Haven) | medium-high |

Out of scope: Le Havre FSRU (left 2026-01), Mukran (Baltic), Fos (Mediterranean). Stationary units (FSRU / regas barge)
excluded by IMO, MMSI (incl. former MMSIs) and name: *Höegh Esperanza*, *Excelsior*, *Höegh Gannet*, *Energos Force*,
*Energos Igloo* (ex *Golar Igloo*), *Eemshaven LNG* (ex *Exmar S188*). Approach box per terminal ± 0.30° lat × ± 0.45° lon.
Vessel classes by length overall (registered priors): small-scale 100-160 m (10k m³), mid-scale 160-250 m (30k),
conventional 250-288 m (145k, draught range 1.9 m), modern 288-305 m (174k, 2.2 m), Q-Flex 305-330 m (216k, 2.6 m),
Q-Max 330-350 m (266k, 2.5 m). Conversion (IGU World LNG Report 2020): 1 m³ LNG = 585 m³ gas = 24.02 MMBtu.

AIS ingestion (`src/data/ais_ship_tracker.py`):
- **Live:** aisstream.io WebSocket (`AISSTREAM_API_KEY`, only from the environment, inserted at send time, never logged;
  `{"error": …}` → exit 4; a silently dropped key → error log after 5 empty connections). Subscription within 3 s: `PositionReport` + `ShipStaticData` over the 12 approach boxes. A second
  *follow-up* connection (global box + MMSI filter, ≤ 200) listens to tankers for 72 h after they left a berth - crews often
  update the draught only after sailing. A global box without an MMSI filter is refused (world firehose). Reconnect with
  exponential backoff (reset on the first message), silence watchdog 300 s, subscription refresh every 60 s.
- **History:** NMEA 0183 `!xxVDM/VDO` decoder (types 1/2/3/5; checksum, NMEA 4.10 tag block `c:` time, multi-sentence
  type 5 with 60 s fragment expiry) - verified against the public gpsd/pyais reference vectors (identical to pyais 3.2.3).
  **There is no free ship-level AIS archive for the NW-European terminals** (DMA / NOAA cover other waters): a backtest needs
  a purchased extract (replayed through the same path); otherwise the record log from the first live run *is* the data.
- Extracted fields: `mmsi`, `ship_name`, `imo`, `ship_type`, dimensions A/B/C/D, `current_draft` (0.1 m, 0 → None),
  `destination_port`, `eta_utc` (no year in AIS → nearest occurrence to the receipt; 0/24/60 → None), `latitude` /
  `longitude` (91/181 → None), `speed_over_ground` (102.3 → None), course, heading, navigational status.
- Causal timing: `received_at_utc` (measured receipt, or the tag-block / `time_utc` stamp of a replay, `source = *_replay`)
  is the only availability time; `station_time_utc` (aggregator / receiver) is the event time of positions; a station stamp
  > 300 s after the receipt is refused.
- Recording filter (`IngestSpec`): tanker positions (type 80-89) within 5 km of a berth, ≤ 1 per 60 s per vessel, geofence
  transitions always; positions of *any* vessel inside a berth geofence (diagnostics); static reports of tankers and recent
  berth visitors on change or at least every 30 min (heartbeat = proof of "draught not updated"). Log
  `data/ais/records/<UTC day>.jsonl` (append + fsync, truncated last line skipped, failed writes stay buffered; gitignored -
  **not reproducible, back it up**). Filter state is pruned after 96 h of silence (bounded memory, 24/7).

Unloading metric (`src/features/lng_supply_metrics.py`, online state machine in receipt order):
berth visit = first position inside a geofence at SOG ≤ 1 kn → first position outside; D_arr = latest static draught
≤ 72 h before the visit (a report within the first 2 h overrides it); D_dep = a report after the grace period and ≤ 72 h
after departure; **ΔD = D_dep − D_arr** (< 0 = loss of draught = discharge); event if |ΔD| ≥ 1.0 m, dwell ≥ 6 h, tanker
80-89, length ≥ 100 m, not a registered FSRU, dwell ≤ 10 days. One event per visit, `available_at_utc` = receipt of the
record that completes the evidence. Volume = min(1, |ΔD| / class draught range) × class capacity → mcm and GWh;
`supply_injection_gwh` = +energy (unload) / −energy (reload/transshipment). Every closed visit gets one outcome
(ledger: `unload_event`, `reload_event`, `short_visit`, `no_arrival_draught`, `no_draught_update`, `draught_unchanged`,
`draught_change_below_threshold`, `excluded_*`, `stationary_dwell`, `no_static_data`); `visit_quality_report` gives the
event rate among eligible visits per terminal - the first forward-test statistic to look at, before any price.
`supply_injection_asof` sums events with τ − window ≤ `available_at_utc` < τ (strict) per NWE / country / terminal.

Deviations from the mission text (decided before any data contact, reasoning in the module docstrings):
1. **Ship type:** filter = tanker family 80-89 + LNG berth, not type 84 alone - 84 ("hazard category OS", ex "D") is
   crew-entered and not used consistently (*Eemshaven LNG* broadcasts 81, *Höegh Gannet* 84); `ship_type_84` is kept per
   event and a strict-84 run is one `replace(SPEC, ship_type_filter="strict_84")` away (sensitivity, not the primary).
2. **Threshold 1.0 m, not −3.0 m:** the laden-minus-ballast spread of the *reported* draught is ≈ 1.9-2.6 m for every
   class, so −3.0 m would reject nearly every complete discharge; 1.5 / 2.0 / 3.0 m are report-only sensitivities.
3. **Sign:** Draft_Arrived − Draft_Departed (mission formula) is positive for a discharge; the implementation uses
   D_dep − D_arr so that a discharge is the "loss" (−) the mission describes.
4. **Reloads** (Gate, Zeebrugge, Montoir, Dunkerque, Grain reload; Yamal transshipment until the EU ban of 2025-03-26) are
   negative supply, not ignored. **South Hook** (5.7 km from Dragon) and **Stade** were added; Le Havre is excluded.

Tests: `tests/test_ais_lng_tracker.py` (67, offline and synthetic: frozen hashes, fail-closed dependency check, AST guards
(no price imports, no broad `except`), registry coverage / geofence separation / Dragon vs South Hook / FSRU matching /
classes / conversion; NMEA reference vectors, hemispheres, not-available values, checksums, tag blocks, fragment expiry,
station-clock skew, ETA year roll-over; the real cached aisstream payload, static schema, error answer, malformed
payloads; recording filter rate limits / transitions / heartbeat / follow-up list / pruning; subscription guards and key
handling; record log round trip; WebSocket stream with a fake transport (subscribe-first, backoff and reset, auth stop,
subscription update, silence recycle, alert after 5 silent closes - aisstream.io drops an invalid key without an
error frame (observed 2026-10-01), key never logged); detector by hand (full, partial, reload, below threshold, short
visit, pending until dwell, update after departure, follow-up expiry, FSRU, dwell rule, ship type / size / strict-84,
unknown dimensions, arrival rules, departure gap, next berth, Milford Haven, unsorted input); **prefix property** (9 cut
times: truncated log = full-run events up to the cut, later records scrambled without effect); as-of aggregation;
event file round trip; visit ledger; end-to-end NMEA replay and aisstream payloads → recorder → log → event).
Mutation-checked: 40 targeted mutations (arrival = oldest report, no grace override, strict threshold, dwell not
required, emission at report time, sign flip, unclipped fraction, FSRU / dwell / LOA rules off, follow-up never expires,
as-of `≤ τ`, open window start, unknown dims as modern, pending never cancelled, next berth keeps follow-up, visit without
mooring, gap flag off, 84 flag constant, arrival without staleness, NMEA checksum off, unsigned lat/lon, fragments never
expire, skew check off, transitions rate-limited, follow-up incl. vessels inside, global firehose allowed, redaction
changed, backoff never reset, ETA current year only, static change missed, lat 91 / draught 0 kept, MMSI mismatch
accepted, error answer not fatal, pruning live vessels, geofence radius doubled, tanker filter = 84 only, class bounds
shifted, empty-session alert off) - all 40 fail the suite (run with `PYTHONDONTWRITEBYTECODE=1`: same-size mutations otherwise hit stale `.pyc`).
Full suite 1082 passed (Python 3.12, pandas 3.0.6; the new tests also on pandas 2.2.3); `mypy --strict` clean on the
three modules.

Open items (before any return contact):
1. Register a free aisstream.io key (`AISSTREAM_API_KEY` in `.env`), start `bot-ais-recorder`, back up `data/ais/records/`.
2. Confirm the low/medium-confidence berths (Gate jetty 3, Dunkerque) with the first live tracks of moored carriers; a
   correction is a new registry version (and a new spec hash) - allowed now, before any price contact.
3. After ≥ 4 weeks: visit ledger per terminal (how many calls, event rate, `no_draught_update` share, ships outside 80-89
   at LNG berths). If the event rate is low, the draught channel is not a usable signal - falsify before optimising.
4. Ground truth for the detector: GIE **ALSI** terminal inventory / send-out (same API key as AGSI+) - every detected
   discharge should show up as an inventory step at its terminal (D+1). Not wired; a separate data layer.
5. Only then a trial specification (N = 8): e.g. NWE supply injection vs. TTF front month with a forward test.

### 4r. Alt-data module 4 - direct primary REMIT sources (Nord Pool UMM, EEX) & TP latency (branch `feature/eex-direct-remit`)
**Status (2026-10-01): data + measurement layer only, frozen before any contact with prices or returns.** No signal, veto
or strategy uses it; no price or return series is read (AST guard in the tests); `data/dsr_trial_log.json` unchanged.
Client specification `primary-remit-v1-2026-10-01` (SHA-256 `ef0ce360…c46ea0`), latency specification
`remit-latency-v1-2026-10-01` (`4a7b85be…263b3c`, bound to the client hash and to the exposure mapper
`exposure-v1-2026-09-30`) - both pinned in `tests/test_eex_direct_remit.py`; the detector refuses to run if either
dependency changes (fail-closed). A study that trades on the primary stamps is a later, separately registered trial
(**N = 8** or later, own specification, forward test - paper §6.2).

```bash
python3 -m src.data.eex_direct_remit_client --once                               # one Nord Pool poll → data/remit/primary/
docker compose --profile remit up -d bot-remit-primary bot-remit-tp              # 24/7: Nord Pool (+ EEX if credentials) and TP poller
python3 -m src.data.eex_direct_remit_client --backfill 2025-10-01 2026-10-01     # Nord Pool history, every version
python3 -m src.data.eex_direct_remit_client --parse answer.json --format nordpool|rss|eex-json|eex-xml|eex-csv
python3 -m src.features.remit_latency_detector --tp data/remit/backfill/umm_events_A80_A54_backfill.jsonl \
    --primary data/remit/primary/backfill/*.jsonl --out data/remit/primary/latency/matches.csv \
    --summary-json data/remit/primary/latency/summary.json
python3 -m src.features.remit_latency_detector --verify-spec                     # exit 5 if a frozen dependency changed
python3 -m pytest -q tests/test_eex_direct_remit.py
```
```python
from src.data.eex_direct_remit_client import read_messages_jsonl, default_primary_log, to_umm_events
from src.features.remit_latency_detector import match_tp_to_primary, latency_summary, primary_exposure_hypotheses
from src.features.event_metrics import default_load_reference
messages = read_messages_jsonl(default_primary_log("nordpool"))
hyp = primary_exposure_hypotheses(messages, default_load_reference(), basis="fetched")   # victims / beneficiaries at the IIP stamp
```

**Premise check (before building).** The mission states that trial #6 *proved* a 12-57 min TP delay. It did not: 12 / 37 /
57 min (p10 / p50 / p90) is the distance from the TP stamp τ to the entry on the 1h bar grid (§4o), and the "publication
gap" cell (+2.9 bps/day, t 1.98) did not survive Benjamini-Hochberg (p_BH 0.28). The TP-vs-IIP latency was an open item
(§4m, §4o scope 2) - this module measures it.

Sources (endpoints verified 2026-10-01 against live answers; details in the module docstring):

| Source | Channel | Access | Publication stamp |
|---|---|---|---|
| Nord Pool REMIT UMM | REST `ummapi.nordpoolgroup.com/messages` (newest first, `limit`/`skip`, `publicationStart/StopDate`, `messageTypes`, `areas`, `includeOutdated=true` → every superseded version, history back to 2013) and `/messages/{id}/{version}` | public, no key; honest research user agent (Cloudflare blocks `Python-urllib`) | `publicationDate` per version, 100 ns |
| Nord Pool REMIT UMM | RSS 2.0 `ummrss.nordpoolgroup.com/messages/` (latest 200 UMMs, `guid` = `id_version`) | public | `pubDate` = `publicationDate` to the second (200/200) |
| EEX Transparency | DataSource REST `api1.datasource.eex-group.com/getEvent/{json,xml,csv}`, symbol `NonUsabilityGenerationPower`, `Update_Start/End` (UTC, minute) | **paid** subscription (from 550 EUR/month), Basic auth from `EEX_DATASOURCE_USER` / `EEX_DATASOURCE_PASSWORD` only; < 360 calls per symbol/country/hour | `PublicationTimeStamp` (not `ModificationTimeStamp`, the dispatcher's edit) |

- Who publishes on Nord Pool: Fortum, TVO/PVO, Helen (FI), **Electrabel/Engie** (BE, FR, NL, DE-TenneT), Nordic and Baltic
  generators - i.e. FORTUM and ENGI of the EUR universe. RWE, Uniper, EnBW, LEAG, Verbund report on EEX; Enel/Endesa,
  A2A, Iberdrola, EDP mostly on GME / OMIE platforms (not covered).
- **EEX is not live-tested:** the public website loads its UMM table from `api.eex-group.com/pub/...`, which answers
  non-browser requests with HTTP 403 - not circumvented (no header spoofing). The DataSource client follows the API
  User Guide v008 (§5.5, §5.6.2.1, §6.1, §7.3/7.4); the guide documents single records only, so the parser accepts any
  JSON/XML/CSV envelope that contains records (`eex_envelope_verified = False`). The guide's own example is not additive
  (installed 108, available 18, NUM 42 MW): `NUMCapacity` is authoritative, available = installed − NUM, the reported
  value is kept (`reported_available_mw`). Fuel labels ("Source") are mapped by keyword (`eex_fuel_mapping_verified =
  False`, descriptive only - matching and the registry use EICs).
- Code tables (Nord Pool, cross-checked against the RSS labels of the same 200 messages): `messageType` 1 production,
  2 consumption, 3 transmission, 4 other, 5 market information; `unavailabilityType` 1 unplanned, 2 planned;
  `eventStatus` 1 active, 3 dismissed (2 never observed → refused, never guessed); `fuelType` n = psrType `B{n:02d}`,
  100 = other. Multi-valued filters must be repeated parameters (`areas=A&areas=B`; a comma list is silently misread).
  `unavailabilityTypes` / `eventStatuses` filters are ignored by the API.

Message model (`PrimaryUmmMessage`, one per version; JSONL `data/remit/primary/primary_umm_<source>.jsonl`, append +
fsync, truncated last line skipped, gitignored - **not reproducible, back it up**):
- `publication_timestamp_primary` = IIP stamp of *this* version (version 1 = the Erstmeldung);
  `first_publication_timestamp_primary` = stamp of version 1 whenever known; `fetched_at_utc` = measured arrival (live
  decisions); a stamp > 5 min after the receipt is refused.
- Units: Nord Pool `generationUnits` (generation-unit EIC + production unit) or `productionUnits` (production-unit EIC);
  EEX: one EIC of unstated level. Area EIC → zone via `remit_umm_scraper.zone_for_eic` (German control areas → DE_LU /
  DE_AT_LU by date; unregistered areas stay `None`); EEX country → zone for single-zone countries only.
- Fail-safes: every record is validated alone (unknown codes, naive stamps, installed − available ≠ unavailable,
  negative MW, empty periods → rejected and logged; two real cases in the 2026 Nord Pool history: −18 MW and −170 MW).
- Bridge `to_umm_events`: one `UmmEvent` per unit (`document_mrid = source:messageId`, revision = version, series = unit
  EIC, dismissed → A09 cancelled, active → A05 new/update, unplanned → A54), so `event_metrics.grid_shock_frame` and the
  frozen `exposure_mapper` run unchanged.

Pollers: Nord Pool on the publication axis - `[watermark − 10 min, now]` with `includeOutdated=true` (a version
superseded between two polls is still captured with its own stamp), paging until a short page (overflow → failure,
watermark kept), de-duplication by `source:id@version` (3 d), and for a message first seen at version > 1 a lookup of
version 1 (≤ 25 per poll). Optional RSS channel (`--channel rss`): detects new production items, fetches each unseen
version from the API. EEX: one `Update` watermark per country, per-(symbol, country) spacing ≥ 10 s. `run_primary_loop`
stops a source whose credentials are rejected and keeps the others; failed writes stay buffered.

Latency detector (`src/features/remit_latency_detector.py`, one row per TP message):
1. Unit: TP generation unit = primary generation unit; else TP production unit = a primary *production-unit-level* entry.
   A primary entry for a *sibling* generation unit never matches (Vuosaari B4/B5/B6 share one production unit).
2. Window `[τ_TP − 30 d, τ_TP + 1 d]`, same business type (A54/A53) and status class.
3. Content: `exact` = start and end within 60 s and the **available** or the unavailable MW profile equal (± max(1 MW,
   0.5 %)) on every segment longer than 2 min - installed capacities differ between the registers (Combigolfe: TP
   nominalP 425 MW vs. Nord Pool 444 MW, both 40 MW available); `start_peak`; `overlap` (never summarised).
4. Version: latest primary version at the best level ≤ τ_TP + 1 d, then back through the uninterrupted run of identical
   versions (a missing version stops the walk: `version_gap`) → the first stamp from which the content was public.
5. **Δ_Latenz = TP `timestamp_published` − `publication_timestamp_primary`**; Δ_first = TP stamp − version 1 of the
   matched message; Δ_fetched = TP `fetched_at` − primary `fetched_at` only when both were measured live. TP stamps before
   2025-11-11 (batch re-stamps, §4o) are flagged and excluded from the summary.

Integration: `primary_exposure_hypotheses` → victim / beneficiary hypotheses dated at the primary stamp (or arrival);
`annotate_hypotheses_with_tp` adds the first TP stamp of the same outage and the lead over it. Real example: the
Olkiluoto 3 trip of 2026-09-09 (1 600 MW) - Nord Pool v1 at 16:53:53 → FORTUM.HE direct victim (share 0.25, 400 MW); the
TP backfill holds this outage only as revision 2 at 20:30:01 (lead 3.6 h; the TP's first revision is not served by the
historical API).

**First measurement (descriptive, no return contact; vintage 2026-10-01).** TP backfill (34 833 A54 messages, §4o) against
the Nord Pool production history 2025-10-01 → 2026-10-01 (19 932 versions of 8 015 messages; 2 rejected: negative MW versions, every version):

| Subset (content `exact`, credible TP stamp) | n | p10 | p25 | **median** | p75 | p90 | TP first | > 1 min | > 15 min | Δ_first median |
|---|---|---|---|---|---|---|---|---|---|---|
| All TP revisions | 71 | 5.3 s | 12.8 s | **30.2 s** | 1.6 min | 5.9 min | 2.8 % | 29.6 % | 7.0 % | 42.5 min |
| TP revision 1 only | 29 | 6.6 s | 18.8 s | **35.3 s** | 55.9 s | 6.2 min | 0 % | 20.7 % | 6.9 % | 44 s |
| BE (Electrabel) | 32 | 11.0 s | 15.8 s | 23.1 s | 1.4 min | 5.8 min | 6.3 % | | | |
| FI (PVO/TVO, Helen, Fortum, …) | 25 | 2.7 s | 6.6 s | 12.7 s | 4.3 min | 9.7 min | 0 % | | | |
| FR (Electrabel CCGTs) | 14 | 33.7 s | 44.6 s | 49.6 s | 1.1 min | 1.7 min | 0 % | | | |

Funnel: 34 833 TP messages → 897 on a unit that appears on Nord Pool (33 936 have none: IT, ES, PT, DE, AT, most FR) → 190
with a content match (77 `exact`, 58 `start_peak`, 55 `overlap`; no match: 381 different content, 185 type/status - e.g.
TP A54 vs. a planned IIP message, 141 no version in the window) → **71 `exact` with a credible TP stamp** (24 units; 46
Electrabel, 25 Finnish publishers). Two TP-first cases (Flémalle −99 s, Zelzate −22 s). Tail: Saint-Ghislain (TP revision
1 ≈ 30 days after the identical IIP version), Olkiluoto 2 (16 h), Olkiluoto 3 (3.6 h, see above). Exposure integration on
the same history: 249 primary versions mapped (ENGI.PA direct victim 199 × in BE, FORTUM.HE direct victim 19 × in FI,
RWE.DE indirect beneficiary 31 × in DE_LU); everything else is planned (11 996), a later version without a size change
(4 930), or a unit outside the registry (2 613).

Reading: for the content both platforms carry, the TP stamp trails the IIP by **seconds to a few minutes** (median
30 s; p90 6 min), not by 12-57 min; the long tail comes from TP revisions that re-publish content the IIP showed hours or days
earlier (latest-revision-only backfill) and from outages the TP shows days after the first IIP message (Vuosaari B6:
Nord Pool 2026-09-17, TP 2026-09-20). Δ is a *stamp* difference: the TP `createdDateTime` is not proof of API visibility
- the exploitable gap is Δ_fetched from the two live pollers (`bot-remit-primary` + `bot-remit-tp`). Coverage is FI, BE,
FR (Nord Pool publishers only); DE/AT/IT/ES need EEX / GME / OMIE.

Deviations from the mission text (decided before any data contact):
1. EEX "RSS / JSON feeds": no public machine-readable EEX feed exists; the website endpoint is not used (403 for
   non-browser clients). The official DataSource API is implemented and fails closed without a subscription.
2. "DocumentType A80": IIP messages are not ENTSO-E documents; the bridge types generation units as A80, production
   units as A77, unplanned as A54 - the same keys the TP layer and the mapper use.
3. Nord Pool is polled through the REST API (structured, every version, sub-second stamps); the RSS feed is a second,
   independent detection channel, not the data source.
4. Integration reuses the frozen registry and mapper through `UmmEvent` - no second mapping logic, no new hypothesis.

Tests: `tests/test_eex_direct_remit.py` (101; offline: real Nord Pool answers and RSS of 2026-10-01, real TP backfill
messages, the documented EEX record; all fixtures SHA-256-pinned, `tests/fixtures/remit_primary/README.md`): frozen
hashes and fail-closed dependency check, code tables, parser fields to the 100 ns stamp, production- vs. generation-unit
level, dismissed → cancelled, zone rules incl. DE_AT_LU, 13 invalid-record cases, out-of-scope skipping, clock guard,
RSS guards, EEX envelopes/formats (JSON ×4, XML ×2, CSV ×2) and invalid records, transport (repeated parameters, user agent,
backoff, `Retry-After`, 401/403/404, pacing, EEX Basic auth from the environment, password redaction, rate limit),
pollers (window, watermark, overlap, dedupe, paging, overflow, version-1 lookup and 404, RSS channel, EEX per-country
watermarks), backfill window halving, JSONL round trip / truncation / corruption, run loop; detector on the real sample
(7 TP messages → exact matches with hand-checked Δ), sibling-unit guard, no look-ahead (later versions never change a
match), content levels, version-run walk, type/status/window/unit rules, TP-first / resolution / credibility / Δ_fetched,
multiple messages; exposure integration (OL3 → FORTUM victim, Doel 4 production-unit message → ENGI), CLI, AST guards (no
price imports, no broad `except`, credentials only via `os.getenv`). Mutation-checked: 38 targeted mutations (clock guard, code tables, capacity check, first publication, NEW/UPDATE, dismissed, production vs. generation unit, watermark on failure, includeOutdated, comma lists, overlap, version-1 lookup, Retry-After, 403 retry, redaction, EEX spacing / modification stamp / reported availability, DE/AT split, RSS type filter, backfill range filter, dedupe order, truncated line, sibling unit, lead window, status class, earliest message, version gap, run walk, Δ sign, credibility, live-only Δ_fetched, available-profile rule, short segments, uncovered segments, summary filter, outage-level annotation, end tolerance) - all 38 fail the suite (the first round left two survivors, backfill range filter and uncovered profile segments; each got a test). Full suite
1183 passed (Python 3.12, pandas 3.0.6); `mypy --strict` clean on both modules.

Open items:
1. Start `bot-remit-primary` and `bot-remit-tp` (profile `remit`) on the server; back up `data/remit/primary/` and the TP
   poller log. After ≥ 4 weeks: Δ_fetched distribution (the only exploitable latency) per zone.
2. EEX DataSource subscription (or another legal EEX channel) for DE/AT: verify the envelope and the "Source" vocabulary on
   the first answer → new client version (and spec hash).
3. GME (IT) and OMIE (ES/PT) inside-information platforms - most trial-#6 events were Italian or Iberian.
4. Only then a trial specification (N ≥ 8): e.g. victim/beneficiary basket from the Nord Pool Erstmeldung with sub-hourly
   prices, forward test.

### 4s. Command center - terminal tabs of the Streamlit dashboard (branch `feature/eex-direct-remit`)
**Status (2026-10-01): display layer only.** Four tabs in `app.py`, built from `src/dashboard/components/` (each: pure
data functions, tested without a Streamlit runtime, plus one `render_*` function). They read persisted logs and the
frozen layers of §4p-§4r - **no price, no return, no signal, no veto, no new parameter of any study**;
`data/dsr_trial_log.json` unchanged; every frozen hash unchanged (`tests/test_terminal_components.py` re-checks them).
The badges are exposure-mapper *hypotheses*, the latency is a *measurement*; neither is a trading signal.

```bash
docker compose up -d --build bot-dashboard            # new packages: pydeck, plotly (requirements.txt) → rebuild once
docker compose --profile ais up -d bot-ais-recorder   # feeds the GIS + draught tabs (AISSTREAM_API_KEY)
docker compose --profile remit up -d bot-remit-primary bot-remit-tp   # feeds the ticker live (Nord Pool; EEX if keyed)
python3 -m pytest -q tests/test_terminal_components.py
```

| Tab | Module | Reads | Shows |
|---|---|---|---|
| 🗺️ Maritime GIS | `maritime_gis.py` | registry (§4q), `data/ais/records/*.jsonl` (24 h) | pydeck 3D map: one translucent extruded column per berth (radius = geofence, 500 m / South Hook 600 m), footprint ring (pixel-floored, visible at overview zoom), terminal labels; LNG carriers as COG arrows + 15-min SOG vector, ring when moored; FSRUs; service craft grey; KPI row; escaped tooltips (name, MMSI, IMO, type, LOA, destination, ETA, draught, SOG, course, status, age) |
| 📉 LNG Draft Analytics | `draft_analytics.py` | same log (7-60 d) → frozen detector `detect_events` | draught step line per vessel (receipt time), berth visits shaded, events annotated (ΔD → mcm / GWh); live injection calculator; event ledger + visit quality per terminal |
| ⚡ REMIT Incident Ticker | `remit_ticker.py` | `data/remit/primary/*.jsonl` (live + backfill), `data/remit/umm_events_*.jsonl` + TP backfill | unplanned production UMMs in DE (DE_LU, DE_AT_LU), FR, NL, BE, Nordics (NO1-5, SE1-4, DK1-2, FI), newest first; red ▼ SHORT · Victim / green ▲ LONG · Beneficiary badges from `primary_exposure_hypotheses`; Δ_Latenz badge from `match_tp_to_primary`; refresh every 60 s (`st.fragment`) |
| 🛢️ Storage & Regime | `storage_monitor.py` | `data/fundamental/agsi/storage_daily.parquet` (checksum-validated) | KPI per zone (fill, STI, regime = STI sign, STI percentile, Δ7d, net injection); fill vs. 5-year min-max corridor and mean; STI chart DE/NL/FR/IT/EU4 |

Rules built in:
- **Causal display.** GIS: only records received ≤ now; a vessel disappears when its latest position is older than the
  selected age (1-24 h, default 2 h - the recorder keeps tanker positions only within 5 km of a berth); static data
  come from the last 24 h of log. Ticker: only primary versions published ≤ now; TP messages in
  `[since − 1 d, now]` (the detector's lead window). Storage: only gas days with `available_from_utc < now`, headline via
  `storage_asof` (staleness 4 d).
- **No re-implementation.** The calculator applies the registered volume rule (ΔD rounded to 0.1 m, fraction =
  min(1, |ΔD| / class range), IGU conversion) and a test pins it to the detector's own event numbers; the corridor mean
  is pinned to the stored `seasonal_mean_5y_pct`; the ticker latency equals `delta_latency_s` of the frozen detector
  (summary level `exact`, credible TP stamp). A changed dependency hash stops the ticker with an error (fail closed).
- **Latency states.** `matched` (Δ_Latenz in minutes, + = Nord Pool/EEX first, TP-first shown as a warning),
  `no_match` (TP covers the time, but no TP message with the same content - no latency claimed), `no_tp_data` (TP logs
  end before the message). Version-1 rows also show the outage lead = earliest credible TP stamp of the same outage
  in the loaded TP log − Erstmeldung; on the TP backfill (latest revision only) this is an upper bound.
- **Untrusted text.** AIS 6-bit names and REMIT free text can contain `< > & " '`; pydeck tooltips and the ticker HTML
  substitute values verbatim, so every value passes `html.escape` (`common.esc`; tested with an injection string).
- **pydeck literals.** pydeck turns every string prop into a JSON expression (`"meters"` → `@@=meters`), so literal
  props are passed quoted (`"'meters'"`); the TextLayer gets an explicit character set (ASCII + `ü`), since the default
  glyph atlas has no umlaut and Streamlit's JSON renderer rejects `"auto"`. deck.gl 9 parameters: the columns write no
  depth and the 2D layers draw on top (otherwise a moored carrier inside a 120 m column is hidden by the wall). Arrow
  rotation: flat icon, deck.gl angles counter-clockwise → `angle = −COG` (verified by rendering 0/45/90/135°).
- **Basemap.** Carto dark (no key). Mapbox dark if `MAPBOX_API_KEY` is set (environment only).
- **Robust app start.** The terminal imports sit in their own `try/except ImportError`: without pydeck/plotly the four
  tabs show the rebuild command, the live, research and CSS tabs keep working. Fix in the CSS tab (pre-existing):
  the TTF and RWE/DAX downloads ran in two threads, and yfinance's SQLite tz cache raised
  `peewee.OperationalError: database is locked` on a fresh container (observed in the headless start test) - the
  yfinance calls are now serialised in one worker; ENTSO-E still runs in parallel.

Deviations from the mission text:
1. **"LNG carrier = AIS type 84":** the map uses the detector's eligibility (tanker family 80-89, LOA ≥ 100 m or
   unknown) - type 84 alone drops real carriers (§4q, deviation 1); a "nur Typ 84" toggle shows the strict view and
   every tooltip flags type 84.
2. **"Entladung 11.5 m → 8.2 m":** the chart shows reported draughts only (no synthetic curve). The calculator accepts
   the example: ΔD −3.3 m exceeds the registered draught range of every class (1.9-2.6 m), so the fraction is clipped
   at 100 % (modern class: 174 000 m³ LNG = 101.8 mcm gas ≈ 1 225 GWh) and a warning says so.
3. **"Storage_Tightness_Index":** the existing frozen `sti_pp` (§4p) is shown, not a new index; the regime label is its
   sign (trial #7 convention), no new threshold.
4. **Module 4 already existed** on this branch (§4r, commit `34676e3`): not rebuilt; its 101 tests re-run green on
   Python 3.12.

Real-data smoke run (cloud, 2026-10-01, headless Streamlit + Chromium): all seven tabs render without an exception; the
only error banner is the CSS tab's "TTF/ENTSO-E feed not available" (no `ENTSOE_API_KEY` in that environment - by
design). Ticker on the local logs (Nord Pool backfill 19 937 versions + 21 live, TP backfill 34 833, window 7 d,
≥ 50 MW): 67 rows, 27 new outages (7 344 MW), 2 content matches (Coo 5: Nord Pool 20.9 s before the TP), TP data end
2026-09-30 10:32. Storage (gas day 2026-09-28): EU4 70.5 % vs. 87.7 % five-year mean → STI −17.2 pp (DE −27.6, NL −23.2,
FR −9.5, IT −5.1). GIS: no `data/ais/records` yet → terminals only.

Tests: `tests/test_terminal_components.py` (49, offline; AIS and AGSI+ synthetic, REMIT on the pinned real fixtures of
§4r): AST guards (no price imports, no broad `except`, env-only secrets), frozen hashes, registry ↔ geofence layer,
classification (FSRU by IMO/MMSI/former name, tanker family vs. strict 84, LOA rule), causal snapshot / max age /
mooring / heading fallback, SOG vector geometry incl. antimeridian, tooltip escaping, arrow angle, deck JSON (radii,
parameters, quoted literals, no NaN), map provider from the environment, log window and corrupt-file skip,
calculator = detector event, mission example clipped, reload / threshold / unknown class / validation, live estimate,
figure contents, ticker on real fixtures (OL3 v1 → FORTUM.HE victim 0.25 / 400 MW, outage lead 3.6 h, 7 content
matches = detector Δ, Alholmens Δ 2.0 s), causality / TP coverage states / fail-closed, filters and KPIs, HTML
escaping, badge split, storage band = stored seasonal mean, as-of headline, figures, and every tab once in Streamlit's
AppTest runtime. Mutation-checked: 29 targeted mutations (arrow sign, tooltip escaping, future records, max age, LOA
rule, mooring speed, draw-on-top parameters, vector horizon, quoted character set, log window, static lookback,
fraction clip, ΔD rounding, zero-change direction, live estimate window, threshold boundary, ticker look-ahead, TP
window, version-1 lead, unplanned filter, badge roles, card escaping, ≥ / withdrawal filter, TP coverage state, band
years, publication filter, regime sign, week change, `esc`) - all 29 fail the suite. Full suite 1232 passed (Python
3.12, pandas 3.0.6, Streamlit 1.64, pydeck 0.9.3, plotly 7.1); `mypy --strict` clean on `src/dashboard/`.

Open items:
1. Rebuild `bot-dashboard` once (new packages), start `bot-ais-recorder` and the `remit` profile so the tabs fill live.
2. With the first moored carriers: check the berth geofences of low/medium confidence on the map (§4q open item 2).
3. The ticker's live latency is a stamp difference; Δ_fetched (both live pollers) is the exploitable gap - add it to the
   ticker once both pollers have run ≥ 4 weeks (§4r open item 1).

### 4t. Module 5 - event-driven signal engine & alert matrix (branch `feature/signal-execution-engine`)
**Status (2026-10-01): alert / paper mode only - specification frozen before any contact with prices or returns.** The
engine turns REMIT outages, AIS draught anomalies and the AGSI+ storage regime into `TradeSignal`s, applies risk gates,
writes `data/signals_log.json` and sends Telegram / Slack / Teams alerts. **Nothing is routed to a broker; no signal rule
has been tested against returns; `data/dsr_trial_log.json` is unchanged** (AST guard in the tests). Specification
`event-engine-v1-2026-10-01` (SHA-256 `13f33834…c2c575`, bound to the LNG terminal registry `b58817c7…416e98a`) is
pinned in `FROZEN_SPEC_SHA256` and `tests/test_event_engine.py`; the engine refuses to start if the registry moved
(fail-closed). Superseded 2026-10-02 by `event-engine-v2-2026-10-02` (§4u: + AIS discrepancy scan with ENTSOG
nominations) - every v1 rule is unchanged, the v1 hash is re-derived from the v2 payload in the tests - and by
`event-engine-v2.1-2026-10-02` (§4u: relative baseline delta of the AIS scan; v1 and v2 hashes re-derived; **frozen
target specification of trial N = 8**). The signal log *is* the record of a forward test: evaluating it against TTF / power prices is a new,
separately registered trial (**N = 8** or later, paper §6.2) - before that, the confidence score is an uncalibrated,
deterministic number, not a probability.

```bash
docker compose --profile remit --profile signals up -d bot-remit-primary bot-signal-engine   # live: Nord Pool → signals → alerts
python3 -m src.signals.event_engine --follow-remit --no-alerts           # same, log only
python3 -m src.signals.event_engine --replay data/remit/primary/backfill/<file>.jsonl   # dry run: what live would have emitted
python3 -m src.signals.event_engine --sti                                 # STI fraction the gate uses (EU4, as-of now)
python3 -m src.signals.event_engine --verify-spec                         # exit 5 if the freeze is broken
python3 -m src.notifications.alert_manager --show-config                  # configured channels (redacted)
python3 -m src.notifications.alert_manager --test                         # one labelled test card to every channel
python3 -m pytest -q tests/test_event_engine.py tests/test_alert_manager.py tests/test_signal_feed.py
```
```python
from src.signals.event_engine import EventEngine, SignalLog, publish, load_current_sti
from src.notifications.alert_manager import AlertManager
engine, sti = EventEngine(), load_current_sti()                       # STI as a fraction: −0.172 = −17.2 pp
signal = engine.process_remit_event(primary_record_or_flat_dict, sti)  # BUY / NEUTRAL withdrawal / None
signal = engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=sti, vessel_ref=mmsi)
publish([s for s in (signal,) if s], log=SignalLog(), sink=AlertManager())
```

`TradeSignal`: `timestamp` (decision time, ISO-8601 UTC `…Z`), `target_instrument` (registered: `TTF_PROMPT`, `NBP_PROMPT`,
`DE/FR/NL/BE/AT_POWER_BASE`, `NORDIC_POWER_BASE`), `action` (`BUY` / `SELL` / `NEUTRAL`), `volume_mwh` (affected energy of
the event - not an order size), `confidence_score` [0, 1], `trigger_source` (`REMIT_FASTPATH` / `AIS_DISCREPANCY` /
`STORAGE_REGIME`), `reasoning`, `risk_gated`, plus `event_ref` and a derived `signal_id`. Every field is validated.

| Path | Qualifies | Volume | Target / action | Confidence (uncalibrated) |
|---|---|---|---|---|
| REMIT fast path | active, unplanned, concurrent unavailable MW ≥ 500, IIP stamp ≤ 15 min old (> 5 min in the future → refused); one signal per message, a dismissed signalled message → NEUTRAL withdrawal | Σ MW × h over the announced window (= Capacity × Duration for a flat profile) | power plant (any fuel) → power base of its zone; gas supply asset → TTF (GB → NBP); unmapped zone → none · **BUY** | (0.5 + 0.5·min(1, (C − 500)/1 500)) × 0.5^(age/300 s) |
| AIS discrepancy | ΔD at the berth < −1.5 m (0.1 m resolution) while the send-out nomination < 1 000 MWh/h; cooldown 6 h per terminal (+ vessel) | detector volume rule: min(1, \|ΔD\|/class range) × class capacity, IGU → MWh; prior class `modern` | NL/DE/BE/FR terminal → TTF, GB → NBP · **SELL** | fraction × (0.5 + 0.5·(1 − nomination/1 000)) |
| Storage regime | gate state changes (deficit STI < −0.10 / normal / unknown) | 0 | TTF · **NEUTRAL** notice | 1 (measured), 0 if unknown |

Risk gates (every BUY / SELL): **STI gate** - `SELL` and STI < −0.10 → `risk_gated`, confidence × 0.3 (−70 %); STI unknown
(no AGSI+ table or older than the 4-day staleness limit) gates a SELL like a deficit (fail-closed); **kill switch**
tripped → `risk_gated` (confidence unchanged). STI = AGSI+ `sti_pp` / 100 (EU4, strict as-of); an |STI| > 1 is refused as
a unit error. With gas day 2026-09-28 (EU4 −17.2 pp) the gate would block every AIS SELL today.

Operations: `bot-signal-engine` follows `data/remit/primary/primary_umm_{nordpool,eex}.jsonl` from their end (byte offset,
partial lines buffered, rewrite → restart at 0), refreshes the STI hourly, emits a regime notice on change, restores
its dedupe / cooldown / regime state from the signal log at start. Signal log: `{"schema_version": 1, "signals": […]}`,
atomic rewrite (`os.replace`) under an exclusive `flock`; a corrupt file is renamed `…corrupt-<UTC>`, never overwritten
(gitignored - **not reproducible, back it up**). `publish` writes the log first; a failed write never suppresses the
alert. Processing a REMIT record takes well under a millisecond (test: 1 000 events < 1 s).

Alert matrix (`src/notifications/alert_manager.py`): card = badge (🚀 BUY, 📉 SELL, ⏸️ NEUTRAL, ⚠️ RISK GATED), volume,
confidence + text meter, trigger, UTC time, event, reasoning, "Paper-Modus · keine Order" footer. Telegram:
`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`, MarkdownV2 with every reserved character escaped (an unescaped `DE_POWER_BASE`
opens an italic entity → HTTP 400), plain-text resend on a parse error. Webhook: `WEBHOOK_URL` (https only), payload by
host - Slack `mrkdwn` blocks, Teams MessageCard (`*.webhook.office.com`), Teams Workflows Adaptive Card
(`*.logic.azure.com`, `*.powerplatform.com`), Discord, generic `{"text"}`; `WEBHOOK_FORMAT` overrides. 3 attempts on
connection errors / timeouts / 429 / 5xx (backoff 0.5 s · 2^k, `Retry-After` and Telegram `retry_after` up to 10 s), no
retry on other 4xx. Token, webhook URL and its path are redacted from every logged text (a `requests` connection error
prints the URL - with the bot token in it). No channel → one structured `TRADE_SIGNAL {json}` log record (written for
every signal anyway). `dispatch` = synchronous, `dispatch_async` = channels concurrently via `asyncio.to_thread`.
Keys only via `os.getenv`; docker compose passes them from `.env` (`.env.example` lists them).

Dashboard: tab **⚡ Live Signal Feed** (`src/dashboard/components/signal_feed.py`) - window / trigger / action filters,
gated toggle; KPI cards Total Signals, Aktiv BUY : SELL (+ ratio), Risk-Gated, Ø Konfidenz aktiv; bullet meter of the mean
active confidence and one bar per signal (BUY blue / SELL orange / NEUTRAL grey = categorical slots of the dashboard
palette, gated = hatched overlay, never colour alone); table newest first; the newest card exactly as sent. Only
signals stamped ≤ now; refresh every 30 s.

Deviations from the mission text (decided before any data contact):
1. **"TTF_PROMPT bei Gas/LNG-Kraftwerken":** a gas-fired *power plant* outage removes power supply - first-order effect on
   power; its effect on gas is second order and of ambiguous sign (less burn at the unit, more at the replacing marginal
   gas units). Plants are routed to the power instrument of their zone; `TTF_PROMPT` is the target of gas *supply* outages
   (production, LNG regas, pipeline, storage), where "supply loss is bullish" holds for gas.
2. **"DE_POWER_BASE bei Strom":** the live REMIT feed is Nord Pool (FI, BE, FR, NL, DE-TenneT units of Electrabel); an FI
   nuclear trip is not a German event, so the instrument follows the bidding zone (unmapped zones: no signal).
3. **STI units:** AGSI+ stores `sti_pp` in percentage points; the mission's −0.10 is read as a fraction (−10 pp).
4. **Gate scope:** as specified, the STI gate acts on SELL - REMIT signals are BUY by construction, so in practice it gates
   AIS SELLs; unknown STI and a tripped kill switch gate as well (risk first).
5. **Added:** staleness / clock guards, one-signal-per-message dedupe with NEUTRAL withdrawal, AIS cooldown, a NEUTRAL
   regime notice as the only `STORAGE_REGIME` output (trial #7 found no directional storage edge), GB terminals → NBP.
6. **"Execution":** no order routing - README: no strategy here has a validated edge.

Tests: `tests/test_event_engine.py` (110: the three mission tests - 800 MW unplanned CCGT → 38 400 MWh BUY, AIS −2.1 m at
300 MWh/h → SELL, SELL at STI −0.15 → gated with confidence × 0.3; frozen hash, fail-closed registry, spec validation, AST
guards (no price imports, no trial log, no broad `except`, env-only secrets), signal validation and round trip, REMIT
thresholds / staleness / clock skew / dedupe / withdrawal / zone and hub routing / malformed input / kill switch /
concurrent peak, the real Olkiluoto 3 trip of 2026-09-09 (Nord Pool v1 → `NORDIC_POWER_BASE` BUY, 6 880 MWh; v2 ignored),
small / planned / dismissed real messages, sub-second throughput, AIS thresholds after rounding / nomination / Q-Max
clipping / NBP / cooldown / bad input, STI gate boundaries and fail-closed, pp unit guard, regime notices, AGSI+ as-of
loader, signal log atomicity and quarantine, publish, restart state, JSONL follower, follow loop, replay timing),
`tests/test_alert_manager.py` (35: config / redaction, format detection, badges, MarkdownV2 and Slack escaping, payload
families, dispatch, structured fallback, 429 / 5xx / connection retries, no retry on 4xx, Telegram plain fallback, https
guard, async, end-to-end with the engine), `tests/test_signal_feed.py` (6, incl. the tab in Streamlit's AppTest).
Mutation-checked: 47 targeted mutations (≥ vs. > 500 MW, staleness / skew / planned / dedupe off, STI ≤, unknown STI not
gated, no −70 %, gate on BUY, kill switch off, AIS ≤ 1.5 m, nomination >, unclipped fraction, interval edge order, GB hub,
minutes instead of hours, freshness off, pp guard off, repeated withdrawal, cooldown ≤, partial-line buffer, rewrite
detection, restart dedupe, replay basis, quarantine, no rounding, GWh as MWh, sum instead of concurrent peak, gas hub
ignored, regime restore, regime change check, log skipped, feed look-ahead, window bound, gated counted active, hatch off,
MarkdownV2 '.', no retries, Retry-After ignored, redaction off, no plain fallback, http allowed, gated badge, audit log off,
Slack escaping, Retry-After cap, Slack host spoofing) - all 47 fail the suite. Full suite 1384 passed (Python 3.12,
pandas 3.0.6, Streamlit 1.64, plotly 7.1); `mypy --strict` clean on the three modules. Headless Streamlit render of all
tabs with a sample log: no exception.

Open items:
1. Register the forward test **before** looking at any price next to the log (trial N = 8: e.g. REMIT BUY → zone power
   base / TTF drift over a fixed horizon, AIS SELL → TTF), with this frozen specification - no threshold may be tuned
   on the outcome.
2. ~~AIS path is not wired live~~ - wired 2026-10-02 (§4u): ENTSOG send-out nominations per terminal + the detector's
   berth visits (`run_ais_discrepancy_scan`, `bot-signal-ais`); specification `event-engine-v2-2026-10-02` (all v1
   rules unchanged). ~~At today's send-out levels the 1 000 MWh/h level threshold is almost never crossed~~ - replaced
   2026-10-02 by the relative baseline delta `event-engine-v2.1-2026-10-02` (§4u), the target specification of trial
   N = 8; read §4u "Consequence for trial N = 8" before registering the AIS part.
3. Gas-supply REMIT (Gassco / GIE UMMs) is not polled - the `gas_supply` route is only reachable with a flat event.
4. `src/notifications/alert_service.py` (pre-existing) logs `requests` exceptions unredacted - with the Telegram token in
   the URL; route it through `alert_manager.redact` in a separate change.

### 4u. Module 5 - AIS discrepancy trigger: ENTSOG terminal nominations (branch `feature/signal-execution-engine`)
**Status (2026-10-02): alert / paper mode, wired live - specification frozen before any contact with prices or
returns.** The AIS path of §4t now runs on real inputs: the AIS record log (§4q) gives the draught drop at the berth,
the ENTSOG Transparency Platform gives the terminal's official (re)nominated send-out, and `EventEngine` emits a SELL
when the drop is visible on AIS but not yet in the nominations. **Nothing is routed to a broker; no rule has been tested
against returns; `data/dsr_trial_log.json` is unchanged** (AST guards in the tests). Specifications (current, v2.1):
`entsog-lng-sendout-v1.1-2026-10-02` (SHA-256 `50ce250e…dd90e2d`: point registry + send-out rule + 24 h baseline) and
`event-engine-v2.1-2026-10-02` (`069e4044…62b84d`), which embeds the ENTSOG hash, the AIS detector hash
`ais-lng-v1-2026-10-01` (`fd271b02…a72651f`) and the terminal registry hash; the engine refuses to start if any of the
three moved. Provenance chain (all tested): ENTSOG v1.1 → `entsog_client.v1_projection_sha256()` re-derives v1
`bc6cccfc…3ee7517` (registry and forward rule unchanged); engine v2.1 → `v2_projection_sha256()` re-derives v2
`1d5b5ff1…755794ae` (with the ENTSOG v1 hash) and `v1_projection_sha256()` re-derives v1 `13f33834…c2c575`, so every
REMIT / storage rule, the AIS level rule of the direct call and every v2 scan constant are unchanged; only the AIS scan
decision moved from a level to a delta (below, "v2.1"). Records of the signal log carry `engine_spec`.

```bash
docker compose --profile ais --profile signals up -d bot-ais-recorder bot-signal-ais   # live: AIS × ENTSOG → signals → alerts
python3 -m src.signals.event_engine --follow-ais --no-alerts             # same, log only
python3 -m src.signals.event_engine --scan-ais                            # dry run: one scan, prints signals + skip reasons
python3 -m src.data.entsog_client --all                                   # next 6 h + 24 h baseline + Δ of every mapped terminal
python3 -m src.data.entsog_client --terminal NL_GATE --snapshot           # one terminal, raw answer → snapshots/
python3 -m src.data.entsog_client --verify-spec                           # exit 5 if the freeze is broken
python3 -m pytest -q tests/test_entsog_client.py tests/test_event_engine.py
```
```python
from src.data.entsog_client import EntsogClient
from src.signals.event_engine import EventEngine, read_ais_window, publish, SignalLog
EntsogClient().get_latest_terminal_sendout("NL_GATE")         # MWh/h, max of the next 6 h (raises if unknown)
EntsogClient().get_terminal_baseline_24h("NL_GATE")           # MWh/h, mean of the 24 h before ⌊τ⌋ (v1.1, raises if unknown)
engine = EventEngine(nominations=EntsogClient())
signals = engine.run_ais_discrepancy_scan(ais_record_dicts, current_sti=sti)   # → SELL TradeSignals; engine.last_scan
```

ENTSOG client (`src/data/entsog_client.py`): `GET https://transparency.entsog.eu/api/v1/operationalData` (free, no key),
one request per terminal with every grid-entry leg (`pointDirection` = `<operatorKey><pointKey><direction>`),
`indicator=Renomination,Nomination`, `periodType=hour`, `from`/`to` = gas days (06:00 Europe/Brussels, `to` exclusive),
`limit=-1`; values in kWh/h per hourly delivery period, `lastUpdateDateTime` = publication stamp. "No data" is HTTP 404
`{"message":"No result found"}` → empty, not a transport error. Retries on timeouts, connection errors, 429 and 5xx
(back-off 2 s · 2^k, 4 attempts), none on other 4xx; answers are cached 300 s per leg set (the AIS loop scans every
5 min); since v1.1 one request covers the gas days from ⌊τ⌋ − 24 h through τ + 6 h, so the horizon and the baseline of a
scan come from the same answer; every raw answer used is appended to `data/fundamental/entsog/snapshots/<UTC day>.jsonl` (gitignored - the API
keeps no vintage, **back it up** with the signal log).

Point registry (verified 2026-10-02 against `/api/v1/connectionpoints`, `/api/v1/operatorpointdirections` and live hourly
answers; real answers pinned in `tests/fixtures/entsog/`):

| Terminal (registry id) | ENTSOG leg(s): operator · point · entry | Hourly forward data 2026-10-02 | Level (renom., gas day 10-02) |
|---|---|---|---|
| Gate (`NL_GATE`) | GTS · LNG-00027 Gate Terminal (I) | Renomination only (D-1 ≈ 20:20 CEST) | 24 520 MWh/h |
| EemsEnergyTerminal (`NL_EET`) | GTS · LNG-00068 Eems Energy Terminal | Renomination only | 10 831 MWh/h |
| Wilhelmshaven 1 + 2 (`DE_WHV1`, `DE_WHV2`) | OGE · LNG-00083 Wilhelmshaven, LNG-Zone (one point; LNG-00066 / -00080 → 404) | Nomination + Renomination | 9 850 MWh/h (zone) |
| Dunkerque LNG (`FR_DKK`) | Fluxys Belgium · ITP-00519 Dunkerque DKB (BE) **+** NaTran · LNG-00003 Dunkerque LNG / PEG North | Fluxys hourly; **NaTran daily, gas day D on D+1** | Fluxys leg 10 408 MWh/h; total unknown |
| Montoir (`FR_MTX`) | NaTran · LNG-00024 Montoir de Bretagne | **NaTran daily, ex post** (hourly = physical flow `isNA`) | unknown |

Dunkerque's send-out is the sum of both legs: NaTran's daily physical flow of gas day 2026-09-30 (524 GWh) ≈ NaTran
nomination (276 GWh, French share) + Fluxys DKB (≈ 242 GWh, Belgian share in transit to Alveringem).

Send-out rule (frozen): horizon = every hourly period overlapping [τ, τ + 6 h) (7 periods off the full hour, the running
one included); per period and leg the latest valid value, `Renomination` before `Nomination`; terminal value = Σ legs;
**every leg must cover every period** - otherwise `EntsogCoverageError` (an unpublished nomination is unknown, never
zero); `get_latest_terminal_sendout` = **maximum** over the horizon (the engine tests "still below", so one nominated
hour above the threshold means the injection is visible). Baseline rule (v1.1): `get_terminal_baseline_24h` = **mean**
over the 24 complete hourly periods [⌊τ⌋ − 24 h, ⌊τ⌋) (disjoint from the horizon, which holds the running hour), same
value choice and Σ legs, every leg × every hour or `EntsogCoverageError` - a missing hour is never dropped from the mean.
Refused (`EntsogDataError`, for every row of the answer, baseline rows included): a value published after
τ + 5 min, a unit other than kWh/h, negative / non-finite values, an unregistered `tsoItemIdentifier`, a non-hourly
period, two different values with the same stamp; `isNA` / empty = missing.

AIS discrepancy scan (`EventEngine.run_ais_discrepancy_scan`, input = `AisRecord.to_record()` dicts or parsed records):
1. records received after τ are dropped (strict causality, counted); malformed records are logged and skipped;
2. the frozen detector (`detect_events(records, until=τ)`) gives the berth visits and the arrival draught D_arr - nothing
   is re-estimated; vessel eligibility = the detector's (tanker 80-89, length ≥ 100 m, not an FSRU, dwell ≤ 10 days);
3. candidate = a visit at the berth or ended ≤ 12 h before τ whose latest draught report after the arrival grace (and
   before the vessel's next visit) gives ΔD = round(D_now − D_arr, 0.1 m) < −1.5 m, with the current run of
   below-threshold reports starting ≤ 12 h before τ (heartbeats of an old drop do not refresh it; a report back above
   the threshold resets it) - the same D_now-vs-D_arr reading as the dashboard calculator (`latest_visit_estimate`);
4. nominations = `get_latest_terminal_sendout(terminal)` (Nom_Next_6h) and, since v2.1,
   `get_terminal_baseline_24h(terminal)` (Baseline_24h), once per terminal and scan, only for candidates; either unknown
   (unmapped, coverage, transport, contract) → no signal, reason in `last_scan.nomination_errors`;
5. decision (v2.1) = `process_ais_discrepancy(terminal, ΔD, Nom_Next_6h, baseline_24h_mwh=Baseline_24h,
   vessel_ref=<mmsi>@<visit start>)`: stagnant nominations (relative baseline delta, below) → **SELL** `TTF_PROMPT`
   (GB → `NBP_PROMPT`), volume and gates as in §4t, reasoning **"Physical LNG unloading detected (-2.1m draft) with
   stagnant ENTSOG nominations (+718 MWh/h vs 24h base)"** plus both ENTSOG profiles (max / mean / indicator /
   publication stamp of the horizon; mean / min / max / window of the baseline); `event_ref` =
   `<terminal>:<mmsi>@<visit start>`; **one signal per berth visit** (the 12 h window outlives the 6 h cooldown),
   restored from the signal log after a restart. (v2: the level rule "nomination < 1 000 MWh/h", reasoning prefix
   "Physical LNG influx ahead of ENTSOG nominations".)

`bot-signal-ais` (`--follow-ais`) reads the last 5 days of `data/ais/records/` every 300 s (72 h arrival-draught window +
visit), refreshes the STI hourly (an unavailable or unit-broken STI → unknown → SELL gated), publishes through the same
signal log (`flock`) and alert matrix as `bot-signal-engine`, and emits no storage-regime notices (those stay with the
REMIT follower). A scan of 5 synthetic carriers against the live API (2026-10-02 11:31 UTC): Gate 24 520 and
Wilhelmshaven 9 850 MWh/h → "Nominierung zeigt die Einspeisung bereits", Dunkerque / Montoir → `EntsogCoverageError`,
Zeebrugge → unmapped; 0 signals, ≈ 11 s (3 requests).

**Observation at the v2 freeze (data contact with nominations only, no prices) - the motivation of v2.1:** every mapped terminal with hourly data
was sending out 10-25× the frozen 1 000 MWh/h threshold, and the threshold is unchanged (v1). Onshore terminals and
FSRUs discharge a cargo into tank / FSRU storage while send-out follows the shippers' nominations, so a cargo arriving at
a running terminal does not move the nomination at all: as specified, the trigger fires only at a terminal that is
nearly idle (< 4-10 % of today's send-out) while a carrier discharges. Expect ≈ 0 AIS signals in normal operation.
This is a property of the hypothesis, not a bug - it is recorded here so that nobody "fixes" the threshold after seeing
returns. A rule that measures what the mission means ("discharge not yet reflected") - e.g. a nomination *step* vs. the
trailing level, or GIE ALSI inventory vs. send-out - would be a new specification version, decided before any price is
laid next to the signal log. → Done the same day as v2.1 (below), before any price contact.

#### v2.1 - relative baseline delta (2026-10-02) = frozen target specification of trial N = 8
The static level test is replaced in the scan by a delta against the terminal's own trailing nomination level. Decided
after the nomination-level contact above only; no price or return has been read.

| Quantity | Definition (frozen) |
|---|---|
| Nom_Next_6h | `get_latest_terminal_sendout` = maximum hourly (re)nominated send-out over the periods overlapping [τ, τ + 6 h) (v1 rule, unchanged) |
| Baseline_24h | `get_terminal_baseline_24h` = mean over the 24 complete hourly periods [⌊τ⌋ − 24 h, ⌊τ⌋), Renomination > Nomination, Σ legs, every leg × every hour or `EntsogCoverageError` |
| Nom_Increase | Nom_Next_6h − Baseline_24h |
| stagnant | Nom_Increase < 1 000 MWh/h **or** Nom_Next_6h ≤ 1.05 × Baseline_24h |
| signal | ΔD < −1.5 m with onset ≤ 12 h (unchanged) **and** stagnant → SELL `TTF_PROMPT` (GB → `NBP_PROMPT`); not stagnant → no signal ("Markt hat die Entladung antizipiert") |
| confidence | fraction × (0.5 + 0.5 · gap), gap = clip(1 − max(Nom_Increase, 0) / allowance, 0, 1), allowance = max(1 000 MWh/h, 5 % · Baseline_24h) - uncalibrated |
| constants | `ais_nomination_rule = "max_next_6h_minus_mean_last_24h"`, `ais_min_nomination_increase_mwh_h = 1000`, `ais_max_nomination_ratio = 1.05` (ENTSOG: `baseline_hours = 24`, `baseline_aggregation = "mean_of_hourly_terminal_sum"`) |
| unchanged | draught threshold and rounding, 12 h onset window, detector eligibility, volume rule, one signal per berth visit, 6 h cooldown, STI / kill-switch gates, REMIT and storage paths |

Interpretation decisions (before any price contact):
1. **"oder" = logical OR.** Effective allowance max(+1 000 MWh/h, +5 % of the baseline): the absolute bar governs below a
   20 000 MWh/h baseline (EET, Wilhelmshaven), the relative bar above it (Gate: 5 % ≈ 1 190-1 226 MWh/h). A rise counts as
   significant only if it clears both bars. Boundaries: absolute strict (`<`), relative inclusive (`≤`), as specified.
2. Nom_Next_6h stays the v1 **maximum** - the fail-closed side: a 6-7 h maximum against a 24 h mean biases the increase
   upward, i.e. towards *no* signal.
3. The baseline window ends at ⌊τ⌋ and is disjoint from the horizon (which contains the running hour); its rows pass the
   same contract checks; a missing hour makes the baseline unknown (never a mean over fewer hours).
4. One ENTSOG request per terminal covers both windows (gas days from the one containing ⌊τ⌋ − 24 h) → horizon and
   baseline of a decision come from the same answer and the same snapshot record.
5. `process_ais_discrepancy(…, baseline_24h_mwh=None)` keeps the v1 level rule for direct calls; it is identical (action,
   volume, confidence) to the delta rule at baseline 0, the most conservative baseline - tested. The scan always passes
   the measured baseline, never None.
6. Versioning: ENTSOG `entsog-lng-sendout-v1.1-2026-10-02` (baseline fields hashed; v1 re-derived), engine
   `event-engine-v2.1-2026-10-02` (v1 and v2 re-derived). Reasoning headline in English as specified, details German
   like every other reasoning.

Live check at the freeze (2026-10-02 12:32 UTC, `python3 -m src.data.entsog_client --all`; nominations only):

| Terminal | Nom_Next_6h | Baseline_24h | Nom_Increase | v2.1 on a discharge |
|---|---|---|---|---|
| Gate (`NL_GATE`) | 24 520 | 23 802 (min 23 443, max 24 520) | +718 (allowance 1 190) | stagnant → SELL |
| Wilhelmshaven zone (`DE_WHV1/2`) | 9 850 | 9 850 | +0 | stagnant → SELL |
| EemsEnergyTerminal (`NL_EET`) | 10 831 | **unknown** - the API holds no hourly renomination for gas day 10-01 (16 of 24 h missing; only ex-post physical flow) | - | fail-closed until 24 renominated hours exist |
| Dunkerque / Montoir | unknown (NaTran daily, ex post) | - | - | fail-closed (unchanged) |

Synthetic carriers (ΔD −2.1 m, modern class) against the live API: Gate SELL "+718 MWh/h vs 24h base" (confidence
0.667), Wilhelmshaven 1 SELL "+0 MWh/h" (0.955), EET and Dunkerque no signal (coverage); 3 requests.

**Consequence for trial N = 8 (recorded before any price contact):** with flat base-load nominations "stagnant" is the
normal state, not an anomaly - tank / FSRU storage decouples a cargo discharge from the send-out (v2 observation above).
v2.1 therefore fires on practically every eligible discharge ≥ 1.5 m at Gate and Wilhelmshaven (and EET once its
baseline is covered); the ENTSOG leg only removes discharges that shippers renominated upward beyond the allowance.
Trial N = 8 consequently tests, in effect, *"an observed NW-European cargo discharge → TTF prompt drifts down"* - order of
magnitude one signal per eligible cargo, several per week over the three terminals; with today's STI (−17.2 pp) every
SELL is `risk_gated`. Cargo slots are scheduled and commercial AIS sees the same draught change, so the prior for an
exploitable edge is low: this is a falsification test, and no constant above may be tuned on its outcome.

Known design limitation (kept as specified): the 24 h window ending at ⌊τ⌋ overlaps the discharge itself (drop onset up
to 12 h before τ). A nomination step-up h hours before τ enters the baseline with weight h / 24 and shrinks the measured
increase by that share (a +1 300 MWh/h step 8 h before τ reads as +867 → stagnant). A baseline anchored before the berth
arrival would remove the overlap; it would be a new version (v2.2), to be decided before any price is read.

**Trial N = 8 - target specification (frozen 2026-10-02):**
- signal rules = `event-engine-v2.1-2026-10-02` / `069e404485cf05cf165318441a73024d5afa27aad585525f71a1c4e87c62b84d`,
  embedding `entsog-lng-sendout-v1.1-2026-10-02` / `50ce250e1fe72d20846b42e4dbc981b107bb0148c126112f1b7055103dd90e2d`,
  `ais-lng-v1-2026-10-01` / `fd271b02…a72651f` and the terminal registry `b58817c7…416e98a` - pinned together in
  `tests/test_event_engine.py::test_trial_n8_target_specification_is_frozen`; `--verify-spec` exits 5 and the engine
  refuses to start on any drift;
- record = `data/signals_log.json` records with `engine_spec = "event-engine-v2.1-2026-10-02"` (earlier records belong to
  v1 / v2) + `data/ais/records/` + `data/fundamental/entsog/snapshots/` - back up all three;
- still to be registered **before the first price is read** (§4t open item 1): price source per instrument, entry delay
  after the signal stamp, return horizon, cost model, test statistic, treatment of `risk_gated` signals, and the trial
  entry N = 8 in `data/dsr_trial_log.json` (not touched by this change - AST guards). Any rule change after that
  registration is a new trial.

Deviations from the mission text (decided before any data contact with prices):
1. **Terminal list:** "Eemshaven" = `NL_EET`; Wilhelmshaven 1 and 2 have one ENTSOG point (zone send-out); Dunkerque
   and Montoir are mapped but fail closed (NaTran publishes daily values the day after) - no French AIS signal until an
   hourly forward source exists.
2. **"physical flow / entry":** physical flow is published ex post (provisional, past hours only) - the forward test
   uses the entry-direction `Renomination`, else `Nomination`; physical flow is not read.
3. **"Einspeisemenge für die nächsten 6 Stunden":** a single number for six hours → the maximum (fail-closed for a
   "below threshold" test) over the periods overlapping [τ, τ + 6 h), every leg and hour covered.
4. **"Δ < −1.5 m innerhalb der letzten 12 Stunden":** ΔD against the visit's arrival draught (detector), the drop's
   onset ≤ 12 h old; visits at the berth or ended ≤ 12 h ago (crews often update after sailing).
5. **Added:** one signal per berth visit, restart restore, causality filter, detector eligibility, raw snapshots, the
   §4t risk gates (with EU4 STI −17.2 pp on gas day 2026-09-28 every AIS SELL would be `risk_gated`), engine v2.

Tests: `tests/test_entsog_client.py` (90, offline: the mission test - AIS draught drop −2.1 m at Gate + ENTSOG
renomination 300 MWh/h → SELL `TTF_PROMPT` with the reasoning prefix, exact request parameters; nominated ramp inside /
outside the horizon (max), unknown nomination never zero (404, short coverage, gap, `isNA`, 5xx, unit), unmapped
terminal without request, nominations only for candidates, STI deficit / unknown / kill switch gates, threshold after
rounding, 12 h onset boundary, heartbeats vs. correction, next-visit attribution, records after τ, departed carriers,
ineligible vessels (ship type, size, FSRU), malformed records, one signal per visit past the cooldown, two carriers,
restart, follow loop with day logs + signal log + sink, STI unit error in the loop, corrupt day log; horizon and gas-day
windows, renomination priority, Dunkerque two-leg sum and fail-closed, Wilhelmshaven shared point + cache, 12 contract
violations, clock skew, duplicates, foreign indicators, retries / back-off / no retry on 4xx / foreign 404, malformed
answers, cache TTL, snapshots + write failure; the real answers of 2026-10-02 (Gate 24 519.718, Wilhelmshaven 9 850
MWh/h, Dunkerque / Montoir fail closed); frozen hashes, registry, spec validation, engine fail-closed on a moved
ENTSOG / detector hash; AST guards) and `tests/test_event_engine.py` (+1: v1 projection). v2.1 (2026-10-02):
`tests/test_entsog_client.py` 112 (mission acceptance: flat Gate base load 24 520 MWh/h + ΔD −2.1 m → SELL with the
v2.1 headline and one request from gas day 10-01; +3 000 MWh/h over the baseline → no signal; v2 idle case still fires,
running terminal fires where v2 did not, falling nominations, ramp at the horizon edge ±1 MWh/h, 5 % allowance at
30 000 MWh/h, hours outside the window ignored; unknown horizon or baseline never zero (10 cases incl. baseline gap,
`isNA` in the last baseline hour, late window start, contract breach in a baseline row); baseline window, mean, shared
cached request, renomination priority, Dunkerque two-leg sum / fail-closed, missing hour never dropped, real answers →
baseline of gas day 10-02 (Gate 24 519.718, Wilhelmshaven 9 850); v1.1 hash and v1 projection) and
`tests/test_event_engine.py` 151 (acceptance 4 / 5, trial N = 8 pin, v1 + v2 projections, 13-case OR-rule boundary grid,
confidence, v1 ≡ v2.1 at baseline 0, headline format, malformed baseline, STI gate). Mutation-checked: 23 targeted v2.1
mutations (mean → max / min / horizon mean, window incl. running hour, 23 h window, baseline gap tolerated, request window
not widened, `last_baseline` not kept, ENTSOG v1 check off, OR → AND, absolute inclusive, relative strict, relative
branch dropped, scan ignores the baseline, unknown baseline = 0, gap unclipped, allowance absolute only, unsigned headline,
increase reversed, level rule kept with a baseline, negative baseline accepted, v2 check off, v2 projection without the
ENTSOG v1 hash) - all 23 fail the suite. v2 mutation check: 32 targeted
mutations (max → mean, missing leg tolerated, nomination before renomination, kWh not converted, "No result" raised,
future stamp accepted, 5 h horizon, running hour dropped, identifier unchecked, first duplicate kept, cache per terminal,
retry on 4xx, `isNA` read, skew ignored, negative accepted; onset never reset, 12 h boundary exclusive, future records
kept, repeated signals per visit, unknown nomination = 0, no reasoning prefix, restart forgets visits, eligibility
ignored, old departures kept, STI error keeps the old STI, ENTSOG / detector / v1 checks off, ΔD unrounded, threshold
inclusive, first report as D_now, next visit's report attributed) - all 32 fail the suite. Full suite 1475 passed
(Python 3.12, pandas 3.0.6); `mypy --strict` clean on both modules. v2.1: full suite 1537 passed (Python 3.12.14,
pandas 3.0.6); `mypy --strict --follow-imports=silent` clean on both modules.

Open items:
1. Back up `data/fundamental/entsog/snapshots/` together with `data/signals_log.json` and `data/ais/records/` - the three
   together are the forward-test record of the AIS path.
2. ~~Before registering the forward test: level rule (≈ 0 events) or a relative nomination rule?~~ - decided
   2026-10-02 without looking at prices: relative baseline delta, `event-engine-v2.1-2026-10-02`, frozen as the target
   specification of trial N = 8. Remaining before registration: the evaluation protocol (see "Trial N = 8" above).
3. French terminals: an hourly forward source outside ENTSOG (NaTran / Elengy / Dunkerque LNG own transparency pages,
   terminal send-out programmes) would be a separate data layer and a new ENTSOG-spec version.
4. Verified but not mapped (new version needed): Zeebrugge (Fluxys BE-TSO-0001 · LNG-00017 entry, renomination ≈ 1 560
   MWh/h on 2026-10-02), Brunsbüttel (Gasunie Deutschland DE-TSO-0005 · LNG-00060, ≈ 1 500 MWh/h), Stade (LNG-00078: 404,
   commissioning), Grain / Milford Haven (National Gas UK-TSO-0001: 404 for hourly nominations). The small FSRU terminals
   run close to the 1 000 MWh/h level - the only places where the frozen rule could plausibly fire.
5. GIE ALSI terminal inventory / send-out (D+1) as ground truth for the detector remains open (§4q item 4).
6. EET baseline coverage: GTS published no hourly renomination for EET gas day 2026-10-01 (physical flow only) - watch
   whether this recurs; every gap day silences EET for 24 h (fail-closed by design; physical flow is a different,
   ex-post quantity and must not fill the gap).
7. Baseline overlap with the discharge (v2.1 "Known design limitation"): an arrival-anchored baseline would be v2.2 and
   must be decided before any price contact - or explicitly accepted for trial N = 8.

### 4v. Module 6 - global LNG macro arbitrage: mid-voyage pivot & floating storage engine (branch `feature/macro-pivot-engine`)
**Status (2026-10-03): alert / paper mode, not wired live - specification frozen before any contact with prices or
returns.** Module 6 extends the AIS layer from terminal geofences (§4q) to ocean trajectories: a laden LNG carrier that
turns from an Asia route towards NW Europe mid-voyage (destination pivot) or idles far offshore while the TTF curve is in
contango (floating storage) becomes a macro spread signal. Detector `macro-pivot-v1-2026-10-03` (SHA-256
`5bdb0b17…157051`, bound to the hub registry `macro-hubs-v1-2026-10-03` `fe57cbe2…6998b` and the LNG terminal registry
`b58817c7…16e98a`) and engine `macro-engine-v1-2026-10-03` (`726d36a8…b6b5d7`, bound to the detector hash) are pinned in
code and in `tests/test_macro_pivot.py`; both refuse to start if a dependency moved. **No order, no price contact,
`data/dsr_trial_log.json` untouched** (AST guard). Evaluating the macro signal log against JKM / TTF prices is a new
trial (**N ≥ 9**) that must be registered before any such look. **Superseded by v2.2 (§4x):** detector
`macro-pivot-v2.2-2026-10-03` / engine `macro-engine-v2.2-2026-10-03` - memory sampled on the 10-min bucket (first
report), persistent slow-steaming episodes; every rule below is unchanged.

```bash
python3 -m src.signals.macro_engine --verify-spec        # exit 5 if engine, detector, hub or terminal registry moved
python3 -m src.signals.macro_engine --replay extract.jsonl --fleet-file fleet.txt --curve-file ttf_m1_m2.csv --sti 0.02
python3 -m pytest -q tests/test_macro_pivot.py
```
```python
from src.macro.pivot_detector import CalendarSpreadQuote, LngTrajectoryAnalyzer
from src.signals.event_engine import SignalLog
from src.signals.macro_engine import MACRO_SIGNALS_LOG_PATH, MacroSignalEngine, publish_spreads, simulate
analyzer, engine = LngTrajectoryAnalyzer(lng_fleet=fleet_mmsis), MacroSignalEngine()   # fleet = fail-closed universe
analyzer.update_curve(CalendarSpreadQuote(as_of_utc, ttf_m1, ttf_m2))   # TTF M1 / M+1 as published (availability time)
for record in ais_stream:                                              # AisPosition / AisStatic in order of receipt
    for event in analyzer.ingest(record):                              # PivotEvent / SlowSteamingEvent
        spread = engine.process_event(event, current_sti=sti)          # MacroSpreadSignal (2 TradeSignal legs) or None
        publish_spreads([spread] if spread else [], log=SignalLog(MACRO_SIGNALS_LOG_PATH), sink=None)
result = simulate(records, lng_fleet=fleet, curve_quotes=quotes, current_sti=0.02)    # causal backtest replay
```

| Rule | Definition (frozen) |
|---|---|
| Geometry | spherical Earth, R = 3 440.07 nm (terminal-registry radius); haversine, initial bearing, direct problem (dead reckoning), circular mean; scalar (`math`, validated) and vectorised (NumPy, broadcasting) |
| Hubs / routes | `US_GULF` Sabine Pass, `NW_EUROPE` Gate (registry centroid), `EAST_ASIA` Tokyo Bay; waypoints `CAPE_OF_GOOD_HOPE` (35.0°S 18.5°E) and `PANAMA_CANAL` (Limón Bay); Asia routes via Cape or Panama, Europe direct; 47 port reference points (hubs, 12 registry terminals, 30 Atlantic-basin LNG ports) |
| Eligibility | MMSI in `lng_fleet`; type-5 report ≤ 48 h old; no registered FSRU; AIS type 80-89 if broadcast; LOA class conventional / modern / Q-Flex / Q-Max; **laden**: draught ≥ ballast prior + 0.5 × class range (10.50 / 10.40 / 10.90 / 10.85 m); latest position in the Atlantic scope (include box minus Mediterranean and Eastern Pacific boxes) |
| Course classes | moving report (SOG ≥ 5 kn, COG known): ORIGIN if \|COG − bearing to the next Asia-route point\| ≤ 35° and ≥ 20° smaller than to Gate; TARGET symmetrically; else OTHER |
| Destination pivot | baseline [t − 48 h, t − 12 h): ≥ 12 reports over ≥ 18 h; window [t − 12 h, t]: ≥ 6 reports over ≥ 10 h; no gap > 6 h; ORIGIN share(baseline) ≥ 0.75 (route = larger share), TARGET share(window) ≥ 0.75, bearings ≥ 60° apart at the latest report, ETA-mismatch growth ≥ 6 h (declared AIS ETA, route via waypoint, baseline median SOG at both ends); declared ETA required; 72 h cooldown |
| Floating storage | current run of SOG < 11 kn lasting > 24 h (a report ≥ 11 kn ends it, reports without SOG are skipped), no gap > 6 h, every run position ≥ 200 nm from every port reference and in scope; TTF M+1 − M1 > 0 EUR/MWh as of t (published ≤ t, ≤ 96 h old; unknown → no event); one event per run |
| Memory / causality | 48 h horizon; one stored position per vessel and 10-min bucket (the latest); ≤ 320 per vessel; ≤ 5 000 vessels (LRU), vessels silent for 48 h evicted; records received after the decision time and positions older than the vessel's latest are refused; curve strictly as-of |
| Signals | pivot → **`SELL TTF_PROMPT, BUY JKM_PROMPT`**, "Global supply reallocation: Mid-voyage pivot to NW Europe detected" (`MACRO_PIVOT`); floating → **`SELL TTF_PROMPT, BUY TTF_NEXT_MONTH`**, "Floating storage accumulation detected (SOG < 11kn)" (`MACRO_FLOATING_STORAGE`); two `TradeSignal` legs sharing `event_ref`, timestamp, confidence and gate; volume = class cargo energy (modern 174 000 m³ ≈ 1.22 TWh) - not an order size; one spread per event, events older than 1 h refused |
| Confidence | pivot = window share × (0.5 + 0.5 · clip((growth − 6 h) / 18 h, 0, 1)); floating = 0.5 + 0.5 · clip((duration − 24 h) / 24 h, 0, 1) - uncalibrated scores |
| Gates | whole spread, never one leg: kill switch → gated; STI < −0.10 or unknown → gated and confidence × 0.3 (module-5 constants, asserted equal in the tests). At EU4 −17.2 pp (gas day 2026-09-28) every macro spread is gated today |

Module 5 touch points: `event_engine` gains the triggers `MACRO_PIVOT` / `MACRO_FLOATING_STORAGE`, the instruments
`JKM_PROMPT` / `TTF_NEXT_MONTH` and an optional `engine_spec` stamp for `TradeSignal.to_record` / `SignalLog.append`.
No `EventEngineSpec` field changed - `069e4044…62b84d` and the v1 / v2 projections re-verify, the module-5 suite passes
unchanged. Macro legs go to `data/macro_signals_log.json` (stamped `macro-engine-v1-2026-10-03`, gitignored), never into
`data/signals_log.json`, the record of trial N = 8.

Deviations from the mission text (decided before any data contact):
1. **Memory 48 h, not 24 h:** the pivot rule needs a 48 h course history, the slow-steaming rule > 24 h of reports.
2. **Added fail-closed gates:** LNG fleet universe (AIS type 80-89 is every tanker; away from an LNG berth nothing in AIS
   separates an LNG carrier from an oil tanker), laden draught (a ballast leg moves no supply, floating storage needs
   cargo), deep-sea class, Atlantic scope, coverage / gap rules, declared ETA for the pivot, curve staleness.
3. **"Distance to coast / hubs > 200 nm"** = distance to 47 port reference points - a port-proximity proxy, not a
   coastline (none in the repo).
4. **Suez is not an Asia route:** LNG carriers largely avoided the Red Sea since 2024, and from the mid-Atlantic the
   bearings to Gibraltar and to the Channel differ by ≈ 20° - a switch from the Cape route to Suez reads as a pivot to
   Europe until Gibraltar (known false-positive path).
5. **"ETA mismatch explodes"** = its growth over the 12 h window at the baseline service speed (independent of a stale
   declared ETA). In open-ocean geometry (bearings ≥ 90° apart) the course test implies it - a Europe course loses
   ≈ 12 h per 12 h against the Cape plan; it binds near the 60° separation limit.
6. **Detection latency is the price of noise rejection:** the 75 % window share reports a pivot ≈ 9 h after the carrier
   settles on a Europe course (synthetic 12 h turn: 17.5 h after the turn began); a detour of ≤ 3 h never qualifies.
7. Instrument names `JKM_PROMPT` (mission test text "BUY JKM") and `TTF_NEXT_MONTH`.

Economic reading - hypotheses, not findings: a pivot to Europe is the physical arbitrage that *closes* a TTF premium over
JKM (netback), so SELL TTF / BUY JKM bets on spread compression - but cargoes divert *because* the spread is already wide,
so the AIS pivot may lag the price (reverse causality; the forward test must measure the spread *before* the event too).
Floating storage builds *because* the curve is in contango; SELL M1 / BUY M+1 bets that the contango widens (glut /
tank-top reading), whereas the carry trade that floating storage performs tends to narrow it. Both directions are the
mission's and are frozen as such; only the registered forward test can falsify them. Laden carriers commonly slow-steam
at 12-15 kn for fuel economy - the 11 kn bar sits just below that band, so normal slow steaming should rarely trigger;
how often it does is a forward-test diagnostic, not a tuning input.

Data reality (why it is not wired live):
1. **No mid-ocean AIS:** the recorder (§4q) stores positions within 5 km of a registered berth plus a 72 h follow-up of
   departed tankers, from terrestrial aisstream.io receivers (range ≈ tens of nm). Ocean trajectories need satellite AIS
   (commercial S-AIS feed or extract; NMEA extracts load through `ais_ship_tracker --replay-nmea`).
2. **No TTF M1 / M+1 source:** `src.data.futures_fetcher` holds a spliced front month only; the curve is an input
   (`CalendarSpreadQuote`) - without it floating storage fails closed.
3. **No JKM data** in the repo - the JKM leg cannot be evaluated until a source exists.
4. Draught, destination and ETA are crew-entered (§4q): a stale draught misclassifies laden / ballast; a stale ETA biases
   the absolute mismatch (not its growth).

Tests: `tests/test_macro_pivot.py` (96: the three mission tests - storm detour 4 h at COG −40° and 4 h straight towards
Europe → no signal, steady 12 h turn → `SELL TTF_PROMPT, BUY JKM_PROMPT` with ETA growth +12.4 h, 17 → 9 kn for 36 h in
contango → `SELL TTF_PROMPT, BUY TTF_NEXT_MONTH`; geometry against closed forms, scalar = vectorised, direct-problem round
trip, circular angles, ETA mismatch incl. ∞ / naive / negative; hub registry pin; course classes; scope; laden priors;
ineligible vessels (ballast, unknown draught, small class, non-tanker, FSRU, outside fleet, stale static); pivot edges
(Europe-bound from the start, no ETA, short Asia baseline, late tracking start, ETA gate, cooldown, gap, Panama route);
floating edges (backwardation, flat, no / stale / future-only curve, near port, ≤ 24 h, gap, re-arming, 200-quote replay);
memory bounds (10 days of 1-min reports, LRU capacity, silent eviction); causality (post-decision record, out-of-order,
as-of curve, perturbation: later records scrambled → decisions bit-identical); engine (STI deficit / unknown, kill switch,
gate constants = module 5, stale / future / duplicate events, restart dedupe, pp guard, macro log round trip and stamp,
leg consistency); freezes incl. module 5 untouched; spec validation; AST guards; CLI replay). Mutation-checked: 28
targeted mutations (margin dropped, ETA gate off, window share 0.3, bucket append, no time trim, out-of-order accepted,
future record accepted, latest instead of as-of quote, > vs ≥ 24 h, no re-arming, scope exclusions off, offshore test off,
laden test off, fleet filter off, LRU from the wrong end, run gap ignored, contango ≥ 0, curve staleness off, static
staleness off, pivot cooldown off, missing ETA tolerated, ETA sign flipped, bearing formula, STI factor off, dedupe off,
event staleness off, unknown STI not gated, curve fed ahead of time) - all 28 fail the suite. Full suite 1633 passed
(Python 3.12.14, pandas 3.0.6, numpy 2.5.3); `mypy --strict --follow-imports=silent` clean on the three modules,
`event_engine` and the test file. Throughput: 100 carriers × 72 h at 10-min reports (45 200 records) in 4.2 s
≈ 94 µs per record incl. evaluation; 289 stored positions per carrier.

Open items:
1. Satellite AIS source and the fleet universe (e.g. every MMSI with a berth visit in the §4q ledger + a vessel-database
   export of LNG carriers).
2. Point-in-time TTF M1 / M+1 settlements (ICE Endex) and a JKM source as data layers of their own.
3. Register the forward test (N ≥ 9: horizon, instruments, roll, costs, the spread before the event) before reading any
   price next to the macro log; until then the confidence is a score.
4. Dashboard: the ⚡ Live Signal Feed reads `data/signals_log.json` only - a macro tab is a separate change.
5. Coastline distance (e.g. Natural Earth 1:10 m) instead of the port proxy, and other basins (Pacific after Panama, Middle
   East / Australia → Europe) = new hub-registry / detector versions.
6. Floating-storage re-arming defect found by the synthetic run (§4w, finding 1) - fix only as a new detector version.

### 4w. Module 6 - synthetic S-AIS history & DSR backtest pipeline (branch `feature/macro-pivot-engine`)
**Status (2026-10-03): synthetic plumbing / detection / power test - no market data, not a registered trial.**
`data/dsr_trial_log.json`, `data/signals_log.json` and `data/macro_signals_log.json` are never touched (AST guard in
`tests/test_analytics.py`); N of the DSR is an argument (default 9 = the hurdle of the registered module-6 forward test).
The detector and engine of §4v are used unchanged - `verify_spec()` stays clean, both hashes are re-asserted.

```bash
python3 -m src.data.synthetic_ais_generator           # 50 carriers × 182 d × 60 s → data/synthetic_s_ais_6m.jsonl.gz (+ manifest)
python3 -m scripts.run_macro_backtest                 # generate / reuse → replay → detection report → DSR evaluator → report JSON
python3 -m scripts.run_macro_backtest --routing ocean --step-s 600 --data /tmp/ocean.jsonl.gz --power-paths 0   # stress
python3 -m pytest -q tests/test_analytics.py
```

| Layer | Definition |
|---|---|
| Generator `synthetic-s-ais-v1-2026-10-03` (`src/data/synthetic_ais_generator.py`) | 50 carriers of the registry's deep-sea classes (laden / ballast draught from the registry notes, not from the detector's thresholds); cycle Sabine Pass → Cape → Tokyo Bay laden, back in ballast, 36 h port calls, 18 kn, 2 h ramps; great-circle legs of `ROUTE_ASIA_VIA_CAPE` (`--routing ocean`: Yucatán / Jamaica / St Lucia / Cabo São Roque / Ushant / Dover sea lanes); weather detours Poisson 0.5 / day, 3-10° off track for 1-3 h and back; noise SOG σ 0.2 kn, COG σ 0.8°, heading σ 1.5°; one type-1 report per 60 s event time, type 5 every 6 h, receipt = event + 60 s; 5 pivots (hard 30-min turn to Gate after 72 h, AIS destination updated 24 h later) and 5 slow-steaming runs (18 → 9 kn, 1 h ramps, 48 h hold, whole run ≥ 250 nm from every port reference **and** a 30-point coastline proxy), placed on quantile-spread laden departures; closed-form state per minute, streamed in day chunks; `AisRecord.to_record()` lines in replay order, gzip without name / mtime (byte-identical per spec), atomic writes; manifest with spec hash, data SHA-256 and ground truth |
| Market `synthetic-gas-market-v1-2026-10-03` (`src/analytics/dsr_evaluator.py`) | hourly bars 07-16 UTC on weekdays; correlated log random walks TTF M1 / JKM (σ 55 % p.a., ρ 0.75), TTF M+1 = M1 · e^c with OU log calendar spread (mean +3 %, half-life 10 d, sd 2.5 %); **forced reaction**: after the ground-truth event time of every pivot the whole TTF curve (not JKM) drifts −8 % linearly over 72 h and stays; floating storage gets none (negative control); daily 16:00 settlement published 16:30 UTC = the detector's `CalendarSpreadQuote` stream |
| Replay (`src/analytics/macro_replay.py`) | the loop of `macro_engine.simulate` over a stream already in replay order (order checked, `ReplayOrderError`), sharded by `mmsi % workers` - identical to the single replay unless an eviction could differ (fail-closed `ShardEquivalenceError`); single = sharded = `simulate` pinned in the tests; cached by data / detector / engine / curve hash + STI (`data/synthetic_s_ais_6m.replay.json`) |
| Evaluator `macro-dsr-evaluator-v1-2026-10-03` | legs grouped by `event_ref`; gated spreads not traded; entry at the first bar strictly after the signal, exit at the first bar ≥ entry + 72 h; 50 % of capital per leg; costs per side TTF / TTF M+1 1.5 bps, JKM 7.5 bps; ≤ 3 concurrent spreads; daily mark-to-market (Σ daily = Σ net trades); Sharpe √252, max drawdown (additive), hit rate = trades with net > 0 |
| DSR | `src.research.dsr_calculator` (single source of truth) on the daily returns: unbiased skewness, Pearson kurtosis (`scipy.stats`), σ(SR) = √((1 − γ3·SR + (γ4 − 1)/4·SR²)/(T − 1)), SR0 from N and V[SR_n] = 1/(T − 1), DSR = Φ((SR − SR0)/σ); plus PSR(0) and MinTRL(0); pinned on the Bailey & López de Prado (2014) worked example (DSR 0.9004) and an independent re-implementation |
| Diagnostics | detection vs. ground truth (same MMSI and kind, ≤ 168 h after the event; unmatched = false positive); placebo (drift 0, same signals - the calendar curve is asserted identical); cost stress ×2 / ×4; power curve: 200 resampled price paths per drift 0 / −2 / −4 / −8 / −12 %, fixed signals, P(DSR ≥ 95 %) at N = 9 |

Results (2026-10-03; Python 3.12, numpy 2.5.3, pandas 3.0.6, 2 workers):

| Run | Records | Replay | Pivots found / latency | Slow steaming found / latency | False pos. | Trades | Sharpe | Max DD | Hit | DSR (N = 9) | Placebo DSR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| great circle, 60 s (default) | 13 140 400 | 1 069 s (81 µs / record / worker) | 5 / 5, 9.2-9.3 h | 5 / 5, 24.9-25.0 h | **1** | 11 | +3.29 | −2.5 % | 64 % | **91.4 % ❌** | 6.1 % |
| great circle, 600 s | 1 346 800 | 108 s | 5 / 5, 9.4-9.5 h | 5 / 5, 25.0-25.2 h | 0 | 10 | +3.31 | −2.5 % | 70 % | 91.8 % ❌ | 6.2 % |
| ocean sea lanes, 600 s | 1 346 800 | 105 s | 5 / 5, 9.3-9.4 h | 5 / 5, 25.0-25.1 h | 0 | 10 | +3.66 | −1.3 % | 70 % | 98.7 % ✅ | 26 % |

Default run by trigger: pivot 5 trades, hit 100 %, Ø +296 bps (of capital), Sharpe 3.19 - the injected reaction minus the
≈ 9.3 h detection latency (13 % of the 72 h drift is gone before entry); floating storage 6 trades (5 + 1 duplicate), hit
33 %, Ø +17 bps, Sharpe 0.67 - the negative control is noise, as constructed; placebo pivot Ø −24 bps. Daily returns:
skewness +3.4, kurtosis 20.1 (T = 145 trading days, mostly flat) - the non-normality term widens σ(SR) and the DSR misses
95 % although PSR(0) is ≈ 100 %. Cost stress ×2 / ×4: DSR 88.8 / 82.2 %. Power (great circle, 200 paths):

| Forced TTF drift per pivot (72 h) | 0 % | −2 % | −4 % | −8 % | −12 % |
|---|---|---|---|---|---|
| P(DSR ≥ 95 %), N = 9 | 0.0 % | 1.5 % | 5.5 % | 34.0 % | 81.5 % |
| median DSR / median Sharpe | 6.0 % / −0.05 | 22.4 % / +1.04 | 50.2 % / +2.02 | 90.5 % / +3.28 | 98.9 % / +3.92 |

Findings:
1. **Detector defect (macro-pivot-v1): floating storage is re-armed by a report the memory no longer holds.** With
   reports denser than the 10-min bucket (the §4q recorder keeps one per 60 s), a single report ≥ 11 kn sets
   `floating_signalled = False`, the next report of the same bucket overwrites it, and the stored history shows an
   unbroken slow run. Observed on slow-04 (MMSI 999100030): 21:54:29 UTC 11.1 kn, 21:55:29 10.9 kn during the ramp-up
   49 h after onset → a second event; because the 48 h horizon had already cut the run's start, its onset (= `event_ref`)
   differs and the engine's dedupe emits a **second spread** (the 11th trade). Inside the horizon the engine dedupes the
   spread, but the analyzer still counts two events. Not fixed - the specification is frozen; a v2 must re-arm only from
   a stored fast fix (e.g. evaluate re-arming in `_detect_floating` on the thinned history) and key the episode
   independently of the truncated onset. Pinned as a strict `xfail` (`test_known_defect_…`) plus a passing 10-min control.
   **→ Fixed in v2.2 (§4x)**; the `xfail` is now a passing regression test.
2. **Detection works where the synthetic world matches the detector's geometry**: 20 / 20 anomalies, no false positive
   from weather detours ≤ 10°, ballast legs, port calls or the sea-lane variant (courses ≤ ≈ 30° off the Cape bearing).
   This is the expected result, not evidence for real tracks (limitations below).
3. **Latency is structural**: pivot ≈ 9.3 h (75 % of the 12 h window on a Europe course), floating storage ≈ 25 h
   (> 24 h run). Against a 72 h reaction the pivot signal keeps ≈ 87 % of the move; any real reaction faster than ≈ 9 h
   is invisible to this design.
4. **A 6-month forward test is under-powered.** ≈ 5 pivots in 6 months pass DSR at N = 9 in 34 % of price paths even with
   a −8 % TTF move per pivot (≈ 2.8 EUR/MWh, far above anything plausible for single cargoes), and 81 % at −12 %. The
   same signals give DSR 91.4 % on one path and 98.7 % on another - a single run is a coin flip. The registered trial
   needs either far more events (all basins, all diversions, a longer horizon) or must be judged on the event study
   (spread before vs. after detection), not on the Sharpe of a 5-trade book.
5. The placebo and the floating leg stay null (DSR 6 %, Sharpe ≈ 0) - the evaluator does not manufacture an edge.

Deviations from the mission text (decided before the run):
1. The replay streams the file instead of `macro_engine.simulate(list)`: 13 M records do not fit in memory sorted; the
   streaming loop is the same code path and is proven identical (tests). Workers shard by vessel (exact, fail-closed).
2. Slow-steaming runs are placed with a coastline proxy: the great-circle leg crosses the Brazilian bulge, and the port
   list alone would have put a "floating storage" run over inland Brazil. Pivots stay at "after 3 days", which on the
   great circle is the coast of Haiti (no land mask; the detector has none either).
3. The forced TTF drift acts on the whole curve (M1 and M+1) and not on JKM, so the pivot spread carries the injected
   effect and the calendar spread does not (negative control).
4. N = 9 is an input, nothing is registered: a synthetic run is not a hypothesis test on market data and must not inflate
   the N of the real forward test.
5. `src/analytics/` (as specified) sits next to the research package `src/analysis/`; the DSR arithmetic is delegated
   to `src/research/dsr_calculator.py` / `performance.py`, not re-implemented.

Limitations: the synthetic world is the detector's own geometry (great circles, bearings to the registry waypoints, declared
ETA and draught always present, no AIS gaps, no STS / anchorage / bunkering, no Suez / Panama alternatives, no spoofing) -
recall and false-positive rates are upper / lower bounds. Prices are random walks with one injected channel; JKM in
EUR/MWh-equivalent without FX; overnight and weekend gaps are single bar steps; costs are assumptions (TTF 1.5 bps, JKM
7.5 bps per side). The power curve keeps the AIS signals fixed and resamples prices only.

Tests: `tests/test_analytics.py` (68: DSR = Bailey & López de Prado 2014 worked example (0.9004), independent
re-implementation, PSR closed form, skew / kurtosis direction, monotone in N, N = 1 → PSR, V[SR_n] scaling, MinTRL
crossing, invalid input, flat series, PSR calibration under H0 (2 000 null series ≈ 5 %), selection-bias correction
(best of 10 null strategies: PSR passes > 25 %, DSR < 10 %); market grid, determinism, forced drift on TTF only and
linear over 72 h, settlements = curve; evaluator P&L / costs / mark-to-market by hand, strict-after entry, gates and
capacity, hit rate and drawdown, refused spreads and price frames, cost multiplier; generator: vectorised direct problem
= scalar, arc length on the legs, exact distance integral, byte determinism and recorder format, replay order and
counts, eligible fleet (no FSRU), pivot turn and crew update, slow run 9 kn ≥ 250 nm offshore, weather ≤ 10°, hash
fail-closed, spec validation; replay: single = sharded = `simulate`, out-of-order refused, silence → sharding refused,
detection matching; pipeline end to end incl. cache reuse / invalidation and gated STI; CLI; AST guards (no prices, no
trial log, no env, no broad except; DSR delegated; generator independent of the detector); module-6 freezes intact; the
10-min control and the strict `xfail` of finding 1). Full suite 1 700 passed + 1 xfailed (Python 3.12, pandas 3.0.6,
numpy 2.5.3); `mypy --strict --follow-imports=silent` clean on the four new modules and the test file.

### 4x. Module 6 v2.2 - cadence-invariant detector memory & event-study significance test (branch `feature/macro-pivot-engine`)
**Status (2026-10-03): synthetic only, not a registered trial - `data/dsr_trial_log.json`, `data/signals_log.json`,
`data/macro_signals_log.json` untouched (AST guards).** Detector `macro-pivot-v2.2-2026-10-03` (SHA-256 `0b2446b4…f3e54c`)
and engine `macro-engine-v2.2-2026-10-03` (`c59f9476…e81168f` - mapping, gates and confidence unchanged, rebound to the
new detector hash) replace v1 (`5bdb0b17…`, `726d36a8…`); no v1 signal log existed. Frozen again before any contact with
real prices; hub and LNG terminal registries unchanged.

```bash
python3 -m scripts.run_macro_backtest                       # … DSR block, then the closing Event-Study Significance Report
python3 -m scripts.run_macro_backtest --alpha 0.05 --n-trials 9   # family-wise α, Šidák over N (α* = 0.568 %)
python3 -m pytest -q tests/test_macro_pivot.py tests/test_analytics.py
```

**Part 1 - fix of §4w finding 1 (state leak at 60-s cadence).**

| Change | Definition |
|---|---|
| Time buckets | grid of `memory_bucket_s` = 600 s (`bucket_index` = ⌊POSIX s / 600⌋); per vessel only the **first** position received in a bucket is committed; later ones are thinned - counted, nothing else (no memory slot, no run / re-arm state, no evaluation, no `last_decision`). Decisions once per bucket at the committed report's receipt. A 60-s live stream is processed exactly like its 10-min view (`thin_positions`); a 10-min backtest stream on the grid *is* that view. First, not latest / mean: known when the bucket opens (causal, no extra latency). New hashed field `memory_bucket_sampling = "first_report_per_bucket"` |
| Episode state | persistent per-vessel state machine on committed SOG reports: ≥ 11 kn closes the run and re-arms; the first < 11 kn report after it opens a run whose onset is stored and never moved by the 48 h trim (`event_ref` stable; `onset_truncated` = start not observed, i.e. no fast report ≤ 6 h before it) |
| Gaps | a gap > 6 h between two SOG reports restarts the onset (truncated) but **never re-arms** - an unknown stretch cannot open a second episode (`AnalyzerStats.slow_run_restarts`) |
| Out-of-order | positions older than the last committed one no longer refresh `last_seen` / LRU |

Before / after on identical 60-s generator data (20 carriers × 100 d, 2 888 000 records, 3 pivots + 4 slow runs):

| | v1 | v2.2 |
|---|---|---|
| events / spreads | 10 / 10 | 7 / 7 |
| false positives | **3** - duplicate floating spreads (MMSI 999100018, 999100012, 999100020; same run, onset +20 min after the 48 h trim) | 0 |
| DSR (N = 9) | 57.6 % | 84.4 % |
| replay (4 workers) | 59.5 s (20.6 µs / record) | 16.2 s (5.6 µs / record, 90 % thinned) |

Härtetest (`tests/test_macro_pivot.py`): 54 h at 9 kn reported every 60 s with one 11.6 kn report per hour at hh:04 →
v1 30 events / 6 spreads, v2.2 1 / 1, bit-identical to the 10-min view. Intended behaviour changes: a run that started
> 48 h before its detection keeps its true onset; a slow run broken by a gap > 6 h fires 24 h after the gap (v1 waited
until the gap left memory - 78 h instead of 61.5 h in the test); decisions on 60-s data come at the bucket opening
(≤ 10 min later than v1's per-report evaluation, identical on 10-min data).

**Part 2 - event study (`EventStudyEvaluator`, `macro-event-study-v1-2026-10-03`, `src/analytics/dsr_evaluator.py`).**

| Layer | Definition |
|---|---|
| Windows | T0 = signal timestamp (every spread, gated ones included - the gate is a risk overlay); CAR of `TTF_PROMPT` log returns on the bar grid over (T0 − 24 h, T0 + 72 h], as-of prices; CAR path on an hourly event-time grid; CAR_pre = (T0 − 24 h, T0] (leakage / latency), CAR_post = (T0, T0 + 72 h] (H0: E = 0); fail-closed skips (no price before the window, incomplete window, < 50 estimation returns) counted |
| Normal model | **zero mean** (σ̂ = RMS of the last 100 bar returns ending ≤ T0 − 24 h outside every event window; Var(CAR) = σ̂²·n). Option `constant_mean` (MacKinlay 1997; Var = σ̂²·n·(1 + n/L)). Zero mean chosen on synthetic null calibration (600 paths: t 5.7 % / Patell 4.7 % at nominal 5 %; constant mean 6.0 % / 5.7 %, an estimated mean adds ≈ 30 % variance and correlates neighbouring CARs via shared estimation data) - a futures contract's expected return over hours is ≈ 0 |
| Dependence | events of one trigger with overlapping windows (\|ΔT0\| < 96 h) = one cluster = one observation (mean CAR, mean variance) |
| Tests (two-sided) | **primary** Student t on cluster CARs (df = N − 1); robustness: BMP standardised t (event-induced variance), bootstrap percentile interval (10 000, null-centred p), Fisher sign-flip (exact N ≤ 16, floor 2 / 2^N); report only: Patell Z (σ borrowed from the estimation windows) |
| Multiple testing | every test at the Šidák level α* = 1 − (1 − α)^(1/N), α = 5 %, N = `--n-trials` (same N as the DSR): α* = 0.568 % at N = 9 |
| Verdict | SIGNIFICANT ⇔ primary p ≤ α*, sign = side of the trigger's TTF leg (SELL → CAR < 0), BMP ≤ α*, bootstrap interval at 1 − α* excludes 0, sign-flip ≤ α*; FRAGILE = primary only; WRONG_SIGN; NOT_SIGNIFICANT; INSUFFICIENT_EVENTS (< 3 clusters) |
| Power | `event_study_power_curve` - the same resampled price paths and signals as the DSR `power_curve` |

Results (great circle, 600-s cadence - processed like the 60-s set under v2.2; 1 346 800 records, replay 24 s, 4 workers;
detection 10 / 10, latency pivot 9.4-9.5 h / floating 25.0-25.2 h, 0 false positives; DSR 91.8 % at N = 9):

| Trigger (this price path) | N | CAR_pre | CAR_post | t p | BMP p | Patell p | sign-flip p (floor) | Verdict |
|---|---|---|---|---|---|---|---|---|
| MACRO_PIVOT | 5 | +1.99 % | −3.65 % | 13.0 % | 14.2 % | 17.1 % | 18.8 % (6.25 %) | NOT_SIGNIFICANT |
| MACRO_FLOATING_STORAGE (negative control) | 5 | +0.04 % | +0.65 % | 69.7 % | 70.2 % | 78.9 % | 68.8 % (6.25 %) | NOT_SIGNIFICANT |
| MACRO_PIVOT placebo (no injected drift) | 5 | | +3.05 % | 9.1 % | | | | NOT_SIGNIFICANT |

Power, MACRO_PIVOT, 200 price paths, N = 9 (α* = 0.568 %):

| Forced TTF drift per pivot (72 h) | 0 % | −2 % | −4 % | −8 % | −12 % |
|---|---|---|---|---|---|
| P(SIGNIFICANT) | 0 % | 0 % | 0 % | 0 % | 0 % |
| P(primary t ≤ α*, right sign) | 0 % | 0 % | 2.5 % | 7.0 % | 19.0 % |
| P(Patell ≤ α*, right sign) - report only | 0 % | 1.5 % | 6.5 % | 40.5 % | 88.0 % |
| P(DSR ≥ 95 %) - same paths | 0 % | 1.5 % | 5.5 % | 38.5 % | 83.0 % |

Events needed (idealised: pivots 12 days apart, signal 9.3 h after, drift −8 %, N = 9, 200 paths): P(SIGNIFICANT) /
P(t) / P(Patell) = 0 / 15.5 / 71.5 % at 5 events, 39 / 60.5 / 90 % at 9, 75.5 / 82 / 98 % at 12, 94.5 / 95.5 / 99.5 % at 16.

Findings:
1. **The event study is not more powerful than the DSR at 5 events - with the t-test it is less.** At N = 9 trials the
   cross-sectional t has df = 4 and needs \|t\| ≈ 6. The DSR's evidence sits in ≈ 75 active daily returns
   (SR·√T = √T_active · μ/σ - flat days cancel), i.e. it borrows σ from the time series; the Patell statistic does the
   same for the event study and matches the DSR (40.5 / 88 % vs 38.5 / 83 %). What the event study adds is not power but
   the right question per trigger, the leakage window (CAR_pre) and calibrated, interpretable tests.
2. **SIGNIFICANT is unreachable below 9 events by construction**: the sign-flip floor 2 / 2^N exceeds α* for N ≤ 8
   (6.25 % at N = 5). FRAGILE is the ceiling of a 5-event forward test.
3. **Decision before the real forward test (not taken here):** freeze (a) the t-test as specified - needs ≈ 12 pivots
   for 80 % power at −8 % - or (b) Patell as primary (power at 5-9 events, but it assumes no event-induced variance;
   real pivots cluster in volatile markets, so BMP must stay a gate). Either way the event count (all basins / longer
   horizon) is the binding constraint, not the statistic.
4. On the default path the pivot leg's CAR_post (−3.65 %) is pulled up by noise (placebo +3.05 %; difference −6.7 % = the
   injected effect net of latency) - single-path verdicts are coin flips, the power table is the result.

Deviations from the mission text: (1) the zero-mean normal model (calibration above) instead of an unspecified one, the
constant mean kept as an option; (2) overlapping windows are clustered; (3) Šidák with the DSR's N added so the event
study does not reopen the multiple-testing door the DSR closed; (4) Patell reported (not gated) because the power
comparison showed the t-test's df loss; (5) the DSR block is kept (comparison), the event-study report closes the run.

Tests: `tests/test_macro_pivot.py` 107 (+11: Härtetest 60-s spikes, 60-s = 10-min view for pivot / floating / storm /
re-armed run, jittered pings with random spikes, missing SOG and position = `thin_positions`, thinned reports touch no
state, onset kept beyond 48 h, gap restarts without re-arming, `thin_positions` by hand, spec field); `tests/test_analytics.py`
97 (+29: Šidák and sign-flip floor, t = `scipy.stats.ttest_1samp`, BMP and Patell by hand, exact sign-flip by hand and
Monte Carlo, bootstrap, CAR / estimation / variance by hand for both normal models, fail-closed skips and clustering,
verdict table, injected drift → SIGNIFICANT, placebo → NOT_SIGNIFICANT, BUY hypothesis → WRONG_SIGN, N = 9 → FRAGILE,
null calibration (400 paths: t and Patell within [2.5, 8] %), power curve, spec validation, pipeline / CLI report; the
§4w strict `xfail` is now a passing regression test). Full suite 1 740 passed (Python 3.12.14, pandas 3.0.6,
numpy 2.5.3); `mypy --strict --follow-imports=silent` clean on the four modules and both test files.

## 5. Known Research Limitations
- Bar alignment: venues stamping bars off the full hour (observed: hh:55) are mapped to `ceil(stamp, 1h)`.
  Trials #1/#2 ran on the unaligned grid: every VER.VI pair mixed prices ~55 min apart and its
  Corwin-Schultz spread always carried one forward-filled leg (root cause of the 100 % spread vetoes).
- Weather veto backtest uses realised weather as a perfect 48h forecast (look-ahead) → use Open-Meteo Previous-Runs API.
- Default CSS in research is the legacy equity proxy (comparability with trials #1/#2); `--css-source entsoe` gives live parity.
- Live CSS carries no CO2 term (`co2_factor=0.35` but no CO2 series is passed) and uses TTF=F futures, not EGSI spot
  (the research engine of §4h carries CO₂ and strict timing, but is not wired into live);
  one zone (DE-LU) for every pair. No historical fundamental data is persisted in the repo (docs/FUNDAMENTAL_AUDIT.md);
  since 2026-09-27 the fundamental branch holds ENTSO-E day-ahead prices 2015-2026 for 10 zones as data (§4f) - no live
  or research path uses them yet.
- β-mismatch (trials #1–#4): pairs are selected by Engle-Granger on price levels and t½ is measured on the
  log-OLS residual, but the traded series is A/B (β = 1). ln(A/B) = s_t + (β−1)·ln B carries an I(1) term
  whenever β ≠ 1. The `--is-only` spread-specification table quantifies it per pair (β_IS, EG_p_log,
  ADF_p_ratio vs. ADF_p_βspread, t½ of both, drift/σ_s).
- Daily scanner, stage 4: OLS β is attenuated in sub-windows where the common factor barely moves
  (errors-in-variables), so the ±20 % rule can also reject truly cointegrated pairs (conservative).
- Daily universe is today's constituents (survivorship bias documented in `daily_universe.py`). The US sleeve
  (#12) is chosen by 2026 index weights: look-ahead in the universe choice, PCG (Camp Fire / Chapter 11 2018-19)
  not included - its dev folds understate tail risk.
- Purchase taxes (#11, #14): ES/IT/FR FTT and UK SDRT are priced date-exactly. Not modelled: the market-cap
  exemptions (IT < 500 m EUR average cap, FR ≤ 1 bn EUR - no name of the EUR sleeve concerned; `.MI`/`.PA` are
  suffix rules), intraday netting (one order per leg and day), OTC rates, the Belgian TOB (levied via the investor's
  residence / intermediary, not the issuer - ELI.BR untaxed for this book); the hourly live engine prices no FTT.
- Mixed EUR/US book (#12, deactivated in #13): Sharpe annualised with 252 periods on a union calendar of ≈ 260 days (≈ −1.5 %); FX-hedged
  without hedge cost (≲ 5 EUR per round trip); up to 4.5 h slot overlap when a US exit frees a slot for an EUR entry.
- Intraday (§4i): publication time is the SDAC deadline 13:00, not a measurement (results usually ≈ 12:42-12:57;
  decoupling days publish later - the E2 variant covers ≈ 1 h of delay); Yahoo 1h bars only (730 days, no 2022 crisis,
  no quotes, VER.VI hh:55 stamps, EDP.LS without its first hour, closing auction missing in 6 of 8 last bars); the
  1h files are not reproducible from the API (vintage 2026-09-27, back up `data/intraday/`).
- Frontier 2 (§4j): no power futures series (power leg = day-ahead spot proxy, not tradeable), EUA = spot (December
  carry not modelled), TTF/API2 front-month series spliced by Yahoo (roll windows neutralised by calendar rule, not by
  per-contract data), costs from the task (2 bps, 1.25 EUR/lot) - power futures quote wider, 2022 far wider.
- Frontier 3 (§4k): publication times of ENTSO-E actual generation and forecasts are regulatory bounds (actual ≤ 1 h
  after the MTU, DA forecast D−1 18:00), not measurements - real TSO delays are covered only by the latency cells
  (E2, O1); the intraday forecast (A40) is the last stored update, vintage unknown (sensitivity only); ENTSO-E revises
  generation data (vintage 2026-09-28 pinned by the raw cache); DE_LU = Germany without LU (< 1 %); VER.VI and ERG.MI
  are mapped to zones outside their registered price zone (AT, IT_SUD not in the imbalance layer); 1h cells cover only
  2024-09-30 → 2026-09-25.
- Modul A (§4l): ERA5 temperature is a reanalysis, not the vintage of d + 1 (a live port needs station observations);
  weather is realised, no forecast (Open-Meteo previous runs only from 03/2024); the imbalance layer covers DE/FR/ES only
  (AT → DE_LU, BE → FR, PT → ES by registration; IT and FI NaN); FI's cross-zone reference is DE_LU (no coupled neighbour
  in the data); sector benchmark = EXH9.DE (ETF, tracking error vs. SX6P not measured - Yahoo has no index); the hourly
  table (1.1 m rows) is reproducible but large (30 MB); the strategy view rebalances daily by construction of the T+1
  target.
- Plant registry (§4n): ownership is curated from public sources (annual reports, press releases, regulators) - dates
  without a day carry a precision window, but some steps remain approximate (Fortum's Uniper steps to ~78 % undated
  inside 2020, Gissi 89.8 %, Pego 43.75 % vs. 44 %, EBRACC low confidence); ENTSO-E typing is kept (Grosio is B11
  run-of-river although a storage scheme - not counted as flexible; 5 noise-code overrides); A71 lists units ≥ 100 MW
  only, so the beneficiary denominator omits flexible capacity below that and outside the registry; San Quirico /
  San Filippo del Mela CCGT are registered by the TP but their operating status is unverified; market coupling, merit
  order, hedge ratios and interconnector headroom are not modelled.
- REMIT event study (§4o): TP `createdDateTime` is a batch re-stamp for every outage whose latest version predates
  2025-11-11 (TP migration) and the API serves only the latest revision - a TP backfill is no event history (selection
  on later revisions, ≈ 30 % of the outages of the usable regime); τ is the secondary (TP) publication, not the IIP one;
  1h bars put the entry 12-57 min after τ; 11 of 25 names priced intraday.
- AGSI × forecast delta (§4p): only ECMWF has an exact historical T+7 run-to-run shift (Open-Meteo single-run archive
  from 2024-03-14; Previous Runs API ≤ lead 7; GFS single runs from 2026-04-02); one deterministic 00 UTC run, no ensemble;
  6 points / 5 countries with registered gas-consumption weights; AGSI+ serves the latest revision only (no first-release
  vintage); TTF = spliced Yahoo front month with neutralised roll windows (§4j); the sample holds one storage regime switch
  (STI > 0 only in 2024), so direction and period coincide.
- AIS LNG tracker (§4q): draught, destination and ETA are crew-entered (stale, never updated or wrong - the visit ledger
  measures it); terrestrial AIS coverage has gaps (no departure seen → `departure_gap`); aisstream.io keeps no history and
  there is no free ship-level archive for these terminals - history requires a purchased extract, otherwise the live log
  from its first day is the only sample; volumes are class priors (± 30 %), not cargo manifests; ship-to-ship transfers
  outside registered berths and FSRU send-out are invisible; berth coordinates of Gate jetty 3 and Dunkerque are unconfirmed
  by live tracks.
- Primary REMIT sources (§4r): Nord Pool covers FI and Electrabel/Engie (BE, FR, NL, DE-TenneT) only; EEX needs a paid
  DataSource subscription (envelope and fuel vocabulary unverified), GME (IT) and OMIE (ES/PT) are not connected - most
  first disclosures of DE/AT/IT/ES generators are not captured; the backfill latency is a stamp difference (TP
  `createdDateTime` vs. IIP `publicationDate`), not API visibility; the TP backfill holds only the latest revision of each
  outage, so long Δ values can be re-publications of unchanged content.
- Signal engine (§4t): confidence scores and thresholds (500 MW, 15 min, −1.5 m, 1 000 MWh/h, +1 000 MWh/h or 5 % over
  the 24 h baseline, −0.10 STI) are set a priori, not calibrated; volumes are event energies, not position sizes; the REMIT path sees only Nord Pool publishers
  (EEX needs a subscription, GME / OMIE not connected).
- ENTSOG nominations (§4u): the API serves the current (re)nomination only (vintage = the client's snapshots, from the
  first live run); NaTran (Montoir, French leg of Dunkerque) publishes daily values ex post → those terminals fail
  closed; Wilhelmshaven 1 / 2 share one zone point; Zeebrugge, Brunsbüttel, Stade and the GB terminals are not mapped;
  terminal send-out follows shipper nominations out of tank / FSRU storage, not the arrival of a single cargo, so an
  absolute send-out threshold measures "terminal idle", not "cargo not yet visible" - and the v2.1 delta rule is
  "stagnant" for almost every discharge (the ENTSOG filter has little discriminating power); the 24 h baseline window
  overlaps the discharge itself (§4u).
- Macro pivot engine (§4v): no mid-ocean AIS in the repo (the recorder keeps berth-near positions from terrestrial
  receivers) - the detector runs on satellite extracts only; "offshore" is distance to 47 port reference points, not a
  coastline; laden / ballast follows the crew-entered draught and class priors (± 0.3 m); the fleet universe is an input
  (AIS type 80-89 does not separate LNG from oil tankers); Suez re-routing reads as a pivot until Gibraltar; no TTF
  M1 / M+1 or JKM price source - the curve condition is an input and the JKM leg cannot be evaluated yet.
- Synthetic module-6 backtest (§4w): the S-AIS world is generated under the detector's own geometry (great circles,
  registry waypoints, crew data always present, no gaps / STS / anchorage / spoofing) - its 100 % recall and 0-1 false
  positives bound real performance from above / below; prices are random walks with one injected channel (TTF −8 % over
  72 h after each pivot), so its Sharpe measures plumbing, not alpha; nothing is registered in the trial log.
- OU half-life is measured in bars; since script v3 the holding cap converts it to wall-clock hours
  (H = 2.5 · t½_bars · mean h/bar). Trials #2/#3 used the bars value as hours (cap ≈ 0.7–1.4 t½).

## 6. Operations
```bash
docker compose logs bot-scheduler --tail=50 -f
docker compose exec bot-scheduler python3 -m src.cli.kill_cli --status   # --trip / --reset
# After EVERY `git pull` on the server (code is bind-mounted, but running processes keep the
# modules imported at start-up; Streamlit re-runs app.py with stale src.* modules → ImportError):
docker compose restart bot-dashboard bot-scheduler
# after requirements.txt / Dockerfile changes (e.g. pydeck/plotly for the terminal tabs, §4s):
docker compose up -d --build bot-dashboard bot-scheduler
```
Code-version drift (`src/monitoring/code_version.py`): the commit checked out at process start is compared
with the commit on disk. Drift is shown in the dashboard sidebar, logged by every scheduler cycle and
reported in the daily Telegram health check.
