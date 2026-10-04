# energy-relative-value-bot

Quantitative research and execution framework for **European power & utility equities**: a z-score pair-trading
engine with a multi-layer risk architecture (fundamental vetoes, microstructure spread guard, OU-coupled exits), and a
research stack that tested - and falsified - every alpha hypothesis it was built on.

> **Research status (2026-09-29): no tradeable alpha found.** Five isolated hypothesis families were tested under
> pre-registered, leakage-proof protocols with date-exact transaction costs. **0 of 43 pre-registered verdicts
> pass**, no multiplicity-controlled test family contains a discovery, and the single out-of-sample holdout returned
> a Sharpe ratio of −0.06 (DSR 9.0 %). The live engine runs in alert/paper mode only.
>
> 📄 Full paper: [`docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md`](docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md)

---

## Research summary

**Question.** Is there a tradeable alpha in European power and energy equities on EOD and intraday horizons once real
market friction - bid-ask spreads, slippage, commissions, borrow and the ES/FR/IT financial transaction taxes - is
accounted for?

| Frontier | Hypothesis | Decisive result | Verdict |
|---|---|---|---|
| **F1** Statistical arbitrage & pairs | Cointegrated utility pairs revert net of costs | Hourly trials #1-#4 rejected; daily DEV Sharpe 0.85-0.90 (9 trades) → **holdout 2020-2026 Sharpe −0.06, DSR 9.0 %** | ❌ falsified |
| **F2** Power lead-lag & auction impulse | Day-ahead prices lead returns (T+1…T+3) or drive a 13:00 → 17:30 drift | 0/540 BH tests; intraday −1.4 bps per trade (95 % CI ±6.1 bps) vs. 45 bps round trip | ❌ falsified |
| **F3** Clean spark/dark spreads & futures | Margin shocks lead returns; spark/dark/TTF-EUA spreads revert | 0/570 BH tests; futures CSS Sharpe 1.73 earned 98-103 % by a non-tradeable spot leg; TTF↔EUA not cointegrated (EG p 0.33) | ❌ falsified / power futures not testable |
| **F4** Renewable imbalance | Wind/solar forecast errors predict next-session returns | 0/25 verdicts, 0/272 BH tests; reactions are contemporaneous (day 0), priced before ENTSO-E publication | ❌ falsified / partly not proven |
| **F5** ML feature store | 37 point-in-time features predict T+1 sector-relative returns | LightGBM FUND IC +0.0022 (t 0.24), AUC 0.505; 0/37 features, 0/666 interactions above the SHAP null; break-even cost −8 bps | ❌ falsified |
| **Trial #7** Weather × gas storage | ECMWF T+7 forecast shift ±2 °C × EU4 storage vs. 5-year norm → TTF drift T+2…T+5 | 77 events 2024-26: ladder +14.6 bps (t 0.19), shorts −246 bps (wrong sign), forecast shift alone −4.4 bps (t −0.11); Sharpe 0.07, DSR 10 % (N = 7) | ❌ FAIL (not proven; weather component null) |

**Why the market is efficient here** (paper §5): utilities hedge most of their next one to two years of output
forward, so the daily spot print barely touches firm value; public fundamental data (SDAC results, ENTSO-E
generation, settlements) arrive after faster channels (forward curves, TSO real-time data, continuous intraday
trading) have priced them; and financial transaction taxes of 0.10-0.40 % per purchase leg tax exactly the round trips
a relative-value book needs.

**What remains open** (paper §6): quote/tick-level cost calibration, sub-minute event studies with measured publication
timestamps, continuous intraday and balancing prices, genuine power-futures spark spreads (EEX Phelix-DE settlements),
and REMIT inside-information (unplanned outage UMM) event studies - each only as a new pre-registered trial (N ≥ 6)
with a forward test.

**In progress (no return contact yet):** alt-data module 3 - an AIS tracker that turns the draught change of LNG carriers
at the 12 NW-European import terminals into a physical supply-injection event (`DOCUMENTATION.md` §4q). Data and feature
layer frozen 2026-10-01 (`ais-lng-v1-2026-10-01`); the history starts with the live recorder, so any study on it is a
forward test (next trial: N = 8).

**In progress (no return contact yet):** alt-data module 4 - a direct client for the primary REMIT inside-information
platforms (Nord Pool UMM API + RSS with every message version and its own publication stamp; EEX DataSource API, paid,
fail-closed without credentials) and a detector that measures how much later the ENTSO-E TP stamps the same content
(`DOCUMENTATION.md` §4r). First backfill measurement (FI/BE/FR, credible TP stamps, identical content): median
30 s (p90 6 min), i.e. seconds to minutes - not the 12-57 min of trial #6, which was the 1h-bar entry lag. Frozen 2026-10-01
(`primary-remit-v1-2026-10-01`, `remit-latency-v1-2026-10-01`); any trading study on it is a new trial (N ≥ 8).

**Module 5 - event signal engine (alert / paper mode, no return contact yet):** `src/signals/event_engine.py` turns
unplanned REMIT outages ≥ 500 MW (Nord Pool first disclosure, ≤ 15 min old → BUY the zone's power base / TTF for gas
supply), AIS draught drops > 1.5 m at a terminal whose send-out nomination is still < 1 000 MWh/h (→ SELL TTF / NBP) and
the AGSI+ storage regime into `TradeSignal`s with risk gates (SELL blocked and confidence −70 % at STI < −10 pp or unknown
STI; kill switch), logs them to `data/signals_log.json` and alerts via Telegram / Slack / Teams
(`src/notifications/alert_manager.py`). No orders; the specification `event-engine-v1-2026-10-01` is frozen so the signal
log can be evaluated as a registered forward test (N ≥ 8) - until then the confidence is an uncalibrated score
(`DOCUMENTATION.md` §4t).

**Module 5 - AIS discrepancy trigger wired (2026-10-02, alert / paper mode, no return contact):**
`src/data/entsog_client.py` reads the hourly ENTSOG (re)nominations at the grid entry of Gate, EemsEnergyTerminal,
Wilhelmshaven (one zone point for both FSRUs), Dunkerque and Montoir (free API, frozen point registry,
`entsog-lng-sendout-v1-2026-10-02`); `EventEngine.run_ais_discrepancy_scan` crosses every fresh draught drop > 1.5 m
(≤ 12 h, frozen AIS detector) with the maximum nominated send-out of the next 6 h and emits a SELL `TTF_PROMPT` "Physical
LNG influx ahead of ENTSOG nominations" below 1 000 MWh/h (`event-engine-v2-2026-10-02`, every v1 rule unchanged). Unknown
nominations never read as zero: Montoir and Dunkerque fail closed (NaTran publishes daily values the day after). Measured
at the freeze: the mapped terminals send out 9 850-24 520 MWh/h, 10-25× the threshold - the level rule fired only at a
nearly idle terminal (`DOCUMENTATION.md` §4u).

**Module 5 - AIS trigger v2.1: relative baseline delta (2026-10-02, frozen target specification of trial N = 8, no return
contact):** the ENTSOG client adds `get_terminal_baseline_24h` (mean nominated send-out of the 24 complete hours before
the decision, same answer, fail-closed; `entsog-lng-sendout-v1.1-2026-10-02`), and the scan now emits SELL `TTF_PROMPT`
"Physical LNG unloading detected (-X.Xm draft) with stagnant ENTSOG nominations (+Y MWh/h vs 24h base)" when a fresh
draught drop > 1.5 m meets Nom_Next_6h − Baseline_24h < 1 000 MWh/h or Nom_Next_6h ≤ 1.05 × Baseline_24h; a larger rise
means the market anticipated the discharge → no signal (`event-engine-v2.1-2026-10-02`, v1 and v2 hashes re-derived).
Live at the freeze: Gate +718 MWh/h, Wilhelmshaven +0 → stagnant, so the rule now fires on practically every eligible
discharge - trial N = 8 effectively tests "observed NWE cargo discharge → TTF drift" (`DOCUMENTATION.md` §4u).

**Module 5 - AIS trigger v2.3: anchored baseline (2026-10-04, frozen target specification of trial N = 8, no return
contact):** the 24 h baseline now ends at the berth arrival of the discharging carrier ([⌊A⌋ − 24 h, ⌊A⌋), ENTSOG
`get_terminal_baseline_24h(terminal, anchor=A)`) instead of at the decision time - a slow discharge reported late no
longer drags the market's renomination response into its own reference level (a +1 300 MWh/h step 8 h before the
trigger read as +867 → false SELL). Forward check, decision rule and numbers unchanged; headline "… vs 24h anchored
baseline at arrival" (`event-engine-v2.3-2026-10-04`, v1 / v2 / v2.1 hashes re-derived, ENTSOG spec unchanged; there is
no event-engine v2.2).

**Command center (display only):** the Streamlit dashboard has four terminal tabs - a pydeck 3D map of the 12 LNG
terminal geofences with AIS carriers (COG/SOG vectors), LNG draught analytics with an injection calculator (the detector's
rule), a REMIT incident ticker (unplanned outages DE/FR/NL/BE/Nordics, exposure-mapper badges, Δ_Latenz vs. ENTSO-E) and
an AGSI+ storage monitor (5-year corridor, STI) - all read persisted logs and frozen layers, none is a signal
(`DOCUMENTATION.md` §4s) - plus the **⚡ Live Signal Feed** of module 5 (signal table, BUY : SELL, risk-gated count,
confidence meter; §4t).

## Research protocol

- **Pre-registration:** every study's specification is a code constant, SHA-256-hashed and pinned in a test,
  committed before the first contact with the real target; one real run, no recalibration afterwards.
- **Zero look-ahead:** every datum carries its publication time; strict as-of joins with staleness limits; a
  perturbation test proves decisions are bit-identical when later data are scrambled.
- **Validation:** chronological 60/40 splits with embargo, purged k-fold and purged group time-series splits
  (López de Prado), annual-refit walk-forward, a single-use holdout locked in code (`HOLDOUT_CONSUMED`).
- **Multiple testing:** Benjamini-Hochberg FDR per family, Westfall-Young max-statistic FWER for SHAP importance,
  rotation nulls, Deflated / Probabilistic Sharpe Ratio with a persistent trial log (`data/dsr_trial_log.json`,
  N = 5 on the research server).
- **Execution reality:** Corwin-Schultz / EDGE spreads, 35 bps reference round trip, commissions, borrow, and
  date-exact ES / FR / IT FTT (plus UK SDRT) dated at settlement.

## System architecture (live engine)

| Layer | Rule |
|---|---|
| Signal | ratio / β-spread z-score, entry \|Z\| ≥ 2.4, exit \|Z\| ≤ 0.5, hard stop 3.8σ, candidates ranked by \|Z\| |
| Exits | OU half-life holding cap, time-dynamic decay stop (disabled until validated), frozen or rolling exit frame |
| Veto 1 | Clean Spark Spread z-score (DE-LU) - *no empirical support as a predictive filter (F2/F3)* |
| Veto 2 | wind/solar weather veto - *no empirical support (F4/F5)* |
| Execution guard | smoothed Corwin-Schultz / EDGE spread guard; max 3 concurrent pairs |
| State & ops | DuckDB ledger, Streamlit command center (live, terminal tabs, research), Telegram alerts, kill switch, code-version drift check |

## Repository layout

```
src/
├── strategies/pair_rules.py   # entry/exit precedence, |Z| ranking (live = backtest)
├── execution/hourly_job.py    # live cycle: exits → ranked entries → atomic DuckDB commit
│                              # + module 5.5: equity router (three-statement alpha), CVXPY optimizer, IBKR stubs
├── data/                      # research data layers: daily equities, ENTSO-E prices (10 zones), commodities,
│                              # futures, wind/solar imbalance, intraday 1h, ERA5 weather, benchmarks, REMIT, AGSI+,
│                              # AIS LNG tracker + NW-Europe LNG terminal registry (alt-data module 3),
│                              # direct primary REMIT client: Nord Pool UMM API/RSS, EEX DataSource (module 4),
│                              # ENTSOG LNG terminal send-out nominations + 24 h baseline (module 5 AIS trigger)
├── features/                  # pair signals, OU half-life, microstructure spreads, point-in-time feature store,
│                              # LNG terminal supply injection events (AIS draught change at the berth),
│                              # REMIT latency detector (TP stamp vs. primary IIP stamp, module 4)
├── analysis/                  # scanner, cost model (FTT), lead-lag, CSS/CDS, intraday impulse, futures, imbalance, ML
├── backtest/                  # inner walk-forward, holdout trial A1 (consumed)
├── research/                  # hourly walk-forward trials, DSR calculator + trial registry
├── signals/                   # daily z-score engine (D3) + module 5 event engine (REMIT / AIS / storage → TradeSignal,
│                              # AIS discrepancy scan: AIS record log × ENTSOG nominations, v2.3 anchored baseline)
├── notifications/             # Telegram / webhook alerts; module 5 alert matrix (Markdown cards, Slack / Teams)
├── dashboard/components/      # command-center tabs: maritime GIS (pydeck), draught analytics, REMIT ticker, storage,
│                              # live signal feed (module 5), paper PnL, quantamental stat-arb (module 5.5)
└── legacy_fundamentals/       # quarantined legacy modules (never imported; see docs/FUNDAMENTAL_AUDIT.md)
docs/                          # research paper, audit and generated study reports
tests/                         # 1537 tests (synthetic data; study modules mutation-checked)
```

**Module 5 - paper-trading engine (2026-10-04, simulation only):** `src/execution/paper_trader.py` follows the signal
log and simulates every eligible signal on Yahoo `TTF=F` - fill at the first quote observed *after* the signal (never a
stale or Friday-close price), ± 0.05 EUR/MWh adverse slippage on entry and exit, one 720 MWh lot, 72 h mark-to-market,
then exit; risk-gated, NEUTRAL and power / NBP signals are rejected (no proxy). The protocol `paper-trader-v1-2026-10-04`
was frozen before any signal was priced; the dashboard tab **🧾 Paper Trading & PnL** shows the ledger
(`DOCUMENTATION.md` §4v). Register trial N = 8 before the first fill.

**Module 5.5 - quantamental stat-arb book (2026-10-04, research / paper only, no return contact):**
`src/execution/equity_router.py` translates a TTF / NBP signal into an alpha vector over 14 EU energy equities through a
three-statement model of frozen, uncalibrated priors (income statement: revenue / COGS gas betas × unhedged share;
balance sheet: IAS 2 inventory write-downs; cash flow: collateral calls); `src/execution/optimizer.py` turns it into
dollar- and market-beta-neutral weights with CVXPY (Σw = 0 and Σwβ = 0 to ≤ 1e-12, gross ≤ 1, |wᵢ| ≤ 0.20, round-trip
costs incl. FTT / SDRT, placeholder diagonal covariance, fail-closed to zero weights); `src/execution/ibkr_client.py`
sizes IBKR order stubs that are logged, never transmitted. Dashboard tab **🧮 Quantamental StatArb**. Measured at the
freeze: under the v1 priors the implied cross-sectional spread does not clear two round trips - the cost-aware book
stays flat up to confidence 0.8 (`DOCUMENTATION.md` §4w). Router v2 adds a 100 bps spread hurdle (`MIN_SPREAD_BPS`):
the best tradeable pair reaches at most 66 bps (SELL) / 78 bps (BUY), so every v1-prior signal is blocked and the book
is flat by construction; the tab's slider simulates other hurdles. Any test of the book against returns is a new trial
(N ≥ 9).

**Module 5.5 v3 + module 6 trajectory engine (2026-10-04, research / paper only, no return contact):** router
`equity-router-v3-2026-10-04` replaces the static 100 bps hurdle by `calculate_pair_costs(long, short)` - 10 bps
slippage per leg + date-exact purchase taxes (FR 0.40 %, IT 0.20 %, UK 0.50 %, ES 0.20 %) - and a 15 bps net margin for
the best tradeable pair; `src/signals/trajectory_engine.py` (`MacroPivotScanner`) detects mid-ocean diversions to Europe
(destination change, or > 90° course change held > 12 h) and fires `FLEET_PIVOT_EU` when more than two tankers pivot
within 48 h; the router multiplies a consistent SELL's alphas by 2.5. At 10 bps per leg SELL 0.8 now trades (+6 bps of
NAV net); at the measured 30-40 bps it stays flat unless upscaled. The AIS recorder has no mid-ocean coverage, so the
scanner is silent until satellite AIS is wired (`DOCUMENTATION.md` §4w "v3", §4x).

## Quickstart

```bash
cp .env.example .env    # set ENTSOE_API_KEY; TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID / WEBHOOK_URL for alerts - never commit .env
docker compose up -d --build bot-scheduler bot-dashboard     # live engine (alert/paper) + dashboard on :8501
docker compose --profile ais up -d --build bot-ais-recorder  # AIS LNG recorder (needs AISSTREAM_API_KEY, aisstream.io)
docker compose --profile remit up -d --build bot-remit-primary bot-remit-tp  # primary REMIT (Nord Pool; EEX if keyed) + TP poller
docker compose --profile remit --profile signals up -d bot-signal-engine     # module 5 signals → Telegram / WEBHOOK_URL (paper)
docker compose --profile ais --profile signals up -d bot-signal-ais          # module 5 AIS × ENTSOG discrepancy scan (paper)
docker compose --profile signals up -d bot-paper-trader                      # paper fills + PnL of the module-5 signals (TTF=F)
docker compose --profile research run --rm bot-research python3 -m src.execution.optimizer --scenario SELL 0.8   # module 5.5 what-if book
docker compose --profile research run --rm bot-research python3 -m src.signals.trajectory_engine --scan          # module 6 fleet pivot dry run
docker compose --profile research run --rm bot-research python3 -m pytest -q
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine   # example study
```

After every `git pull` on the server: `docker compose restart bot-dashboard bot-scheduler` (see `DOCUMENTATION.md` §6);
after a `requirements.txt` change (pydeck/plotly for the terminal tabs, cvxpy/ib_insync for module 5.5): `docker compose up -d --build bot-dashboard`.

## Documentation

| Document | Content |
|---|---|
| [`docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md`](docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md) | consolidated research paper (methodology, five frontiers, economics, future directions) |
| [`DOCUMENTATION.md`](DOCUMENTATION.md) | technical and architecture documentation, rule-change ledger, per-study specifications |
| [`docs/FUNDAMENTAL_AUDIT.md`](docs/FUNDAMENTAL_AUDIT.md) | audit of the legacy fundamental stack and the rebuild log |
| [`docs/POWER_LEAD_LAG_RESULTS.md`](docs/POWER_LEAD_LAG_RESULTS.md) | F2 - day-ahead price lead-lag and event study |
| [`docs/INTRADAY_IMPULSE_RESULTS.md`](docs/INTRADAY_IMPULSE_RESULTS.md) | F2 - intraday post-auction impulse |
| [`docs/CLEAN_SPARK_SPREAD_RESULTS.md`](docs/CLEAN_SPARK_SPREAD_RESULTS.md) | F3 - CSS/CDS margin lead-lag |
| [`docs/COMMODITY_FUTURES_RESULTS.md`](docs/COMMODITY_FUTURES_RESULTS.md) | F3 - commodity futures spread engine |
| [`docs/RENEWABLE_IMBALANCE_RESULTS.md`](docs/RENEWABLE_IMBALANCE_RESULTS.md) | F4 - renewable imbalance & grid shock |
| [`docs/ML_FEATURE_STORE_RESULTS.md`](docs/ML_FEATURE_STORE_RESULTS.md) | F5 - feature store & LightGBM regime engine |
| [`docs/AGSI_WEATHER_RESULTS.md`](docs/AGSI_WEATHER_RESULTS.md) | trial #7 - AGSI+ storage × ECMWF forecast shift on TTF |

## Disclaimer

Research code. Nothing in this repository is investment advice. No strategy in it has a validated edge; it must not
be traded with real capital.
