# Equilibrium Without Alpha

## A Pre-Registered Falsification of Five Hypothesis Families in European Power & Utility Equities under Real Market Frictions

**Institutional Quant Research Paper · `energy-relative-value-bot`**

| | |
|---|---|
| Version | 1.0 · 2026-09-29 |
| Status | Final. Consolidates all research up to commit `404701a` (branch `feature/fundamental-power-signals`) |
| Scope | 5 registered DSR trials and 6 pre-registered exploratory studies; data 2014-01 → 2026-09 |
| Primary sources | `DOCUMENTATION.md` §3-§5 · `docs/FUNDAMENTAL_AUDIT.md` · `docs/POWER_LEAD_LAG_RESULTS.md` · `docs/CLEAN_SPARK_SPREAD_RESULTS.md` · `docs/INTRADAY_IMPULSE_RESULTS.md` · `docs/COMMODITY_FUTURES_RESULTS.md` · `docs/RENEWABLE_IMBALANCE_RESULTS.md` · `docs/ML_FEATURE_STORE_RESULTS.md` · hourly trial register (project record, 2026-09-26/27) |
| Trial log | `data/dsr_trial_log.json` on the research server holds **N = 5** registered trials; the repository copy is stale (2 entries) and must not be committed over the server log |
| Reproducibility | every reported number is tied to a code commit and a frozen specification hash (Appendix A) |

> **Reading guide.** This paper orders the research by *economic hypothesis* (Frontiers F1-F5). The repository uses a
> chronological naming ("Frontier 1-3", "Modul A"). Table 1.3 maps one onto the other. All returns are in basis points
> (bps) of traded notional unless stated otherwise; *t* denotes a heteroskedasticity- and autocorrelation-robust
> statistic as defined in §3.3.

---

## Abstract

We ask whether European power-generation and utility equities admit a tradeable, net-of-friction alpha at end-of-day
(EOD) and intraday horizons when conditioned on statistical relative value or on physical energy-market fundamentals.
Using twelve years of data (2014-2026) on 25 EUR-listed utilities, day-ahead auction prices of ten ENTSO-E bidding
zones, TTF gas, EU carbon allowances, API2 coal, ENTSO-E wind/solar forecasts versus actual generation, ERA5
temperature and two years of hourly equity bars, we test five isolated hypothesis families: (F1) statistical
arbitrage in cointegrated pairs; (F2) day-ahead power-price lead-lag and post-auction intraday impulse; (F3) clean
spark/dark spreads and commodity-futures spread reversion; (F4) renewable forecast-error ("grid shock") impulses; and
(F5) a non-linear multi-factor machine-learning feature store. Every exploratory study was specified, hashed and
committed before its first contact with the real target, and the strategy-level holdout was pre-registered before any
holdout data were seen. Inference is corrected for multiple testing (Benjamini-Hochberg,
Westfall-Young max-statistic) and for selection bias (Deflated Sharpe Ratio), and every P&L is net of a date-exact
cost model that includes the Spanish, French and Italian financial transaction taxes (FTT). **Result: 0 of 43
pre-registered pass/fail verdicts pass; not one BH- or FWER-controlled test family across the six exploratory studies
(≈ 3 700 documented tests) contains a discovery; and the single consumed out-of-sample holdout returns a Sharpe ratio
of −0.06 (DSR 9.0 %).** Where effects exist they are contemporaneous (priced before the public data are published),
non-tradeable (spot legs of non-storable commodities), or an order of magnitude smaller than the 45-80 bps round-trip
hurdle. We interpret the evidence as a friction-bounded equilibrium maintained by corporate forward hedging,
real-time information pre-emption and transaction-tax barriers, and we outline a tick-level / REMIT research agenda
that could overturn the conclusion - but only under a new pre-registration and a forward test.

---

## Executive Summary

**Core question.** Is there a tradeable alpha in European power and energy equities, on EOD and intraday horizons,
once real market friction - bid-ask spreads, slippage, commissions, borrow and financial transaction taxes - is
accounted for?

**Core answer.** No. Five isolated hypothesis families were each falsified or left unproven under their
pre-registered criteria. The system's multi-layer architecture (pair signal, CSS veto, weather veto, spread guard)
has no empirically supported layer that carries information net of costs.

**Table E.1 - Results by frontier**

| Frontier | Hypothesis | Sample (real run) | Headline effect (trade direction) | Round-trip hurdle | Verdict |
|---|---|---|---|---|---|
| **F1** Stat-arb pairs | Cointegrated utility pairs revert net of costs | Hourly trials #1-#4 (2024-26); daily DEV 2014-19, **holdout 2020-01-01 → snapshot end (≈ 6.7 years)** | DEV Sharpe 0.85-0.90 on 9 trades (6th look at the validation window) → **holdout Sharpe −0.06**, 7 trades, −125.22 EUR | DSR ≥ 95 % ⇔ Sharpe ≥ 1.09 (N = 5, T ≈ 1 700) | **FAIL** - DSR 9.0 %, negative point estimate |
| **F2** Power lead-lag & auction impulse | DA price leads returns T+1…T+3; extreme auctions drive 13:00→17:30 drift | 2 565 signal days, 1 381 zone events (2015-26); 1 503 intraday events (2024-26) | Spike CAR[−1,+5] generators +0.27 % (t 1.72); intraday primary −1.4 bps (95 % CI ±6.1) | 60-80 bps (pair) / 45 bps (single name) | **FAIL** - 0/540 BH tests; 0/4 variants |
| **F3** CSS/CDS & futures spreads | Margin shocks lead returns; spark/dark/TTF-EUA spreads mean-revert | 1 780-2 168 margin signal days; 2 175 futures grid days (2018-26) | Futures CSS TEST Sharpe 1.73 - **98-103 % of gross P&L from the non-tradeable spot leg**; TTF↔EUA TEST Sharpe −0.19 | 2 bps/leg + 1.25 EUR/lot (futures) | **FAIL** - 0/570 BH tests; 0/3 families |
| **F4** Renewable imbalance | Wind/solar forecast errors predict next-session returns | EOD 2018-26 (73-268 trades/hypothesis); 1h 2024-26 (32-51) | 1h B/wind +55.9 bps (t 2.70, p_BH 0.37, 32 trades); day-0 +27…+39 bps (not tradeable) | 45 bps + FTT | **FAIL** - 0/25 verdicts; 0/272 BH tests |
| **F5** ML feature store | 37 point-in-time features predict T+1 sector-relative returns | HOLD 2023-04-27 → 2026-09-24, 21 470 ticker-days | FUND IC **+0.0022** (t 0.24); AUC **0.5054**; ALL−CTRL +0.0031 (t 0.31) | ≈ 71 bps/day turnover cost | **FAIL** - 0/6 verdicts; 0/37 features, 0/666 interactions |

**Five findings.**

1. **No net alpha in any family.** 0 of 43 pre-registered verdicts pass (5 registered trials, 4 intraday variants,
   3 futures families, 25 imbalance cells, 6 ML verdicts); no multiplicity-controlled family contains a discovery.
2. **The protocol caught four statistical illusions before they reached capital:** a Sharpe of **15.23** on
   synthetic mock data with an implanted lag (legacy stack, §2.5); a futures CSS Sharpe of **1.73** earned entirely by
   a non-tradeable spot leg (§4.3); a daily-pair DEV Sharpe of **0.85-0.90** that became **−0.06** out of sample
   (§4.1); and a US sleeve that selected pairs with BH-p 0.05-0.24 and lost −646.07 EUR on its first look (§4.1).
3. **Information is priced contemporaneously, not with a lag.** Day-0 reactions exist (renewable shocks +27…+39
   bps, renewables on DA-spike days +0.48 %), but the pre-publication placebo is as strong as the event lag and
   nothing carries into the next tradeable interval.
4. **Costs dominate every statistically robust gross effect.** Round trips cost 45 bps (single name) to 60-80 bps
   (pair) plus 0.10-0.40 % FTT per taxed purchase leg; primary gross effects range from −1.4 bps (intraday) to an IC of
   0.002. The only two cells whose gross point estimate exceeds the hurdle (F4) are net +10 bps with t ≤ 0.53. The ML
   strategy's break-even round-trip cost is **negative** (−8 bps).
5. **The equilibrium has an economic explanation** (§5): utilities hedge 60-100 % of the next one to two years'
   output forward; by our reading the day-ahead print is largely anticipated before it is published and real-time
   grid information pre-empts the ENTSO-E publication (inferred from the timing pattern, not measured); and FTTs tax
   precisely the round trips a relative-value book needs.

**Decisions implied.** The live engine remains alert/paper-only; neither veto layer (CSS, weather) is empirically
supported as a predictive filter; the 2020-2026 holdout of the EUR sleeve is consumed and locked in code
(`HOLDOUT_CONSUMED`); any new hypothesis is trial N ≥ 6 and requires a forward (paper) test.

---

## 1. Introduction

### 1.1 Motivation and system context

`energy-relative-value-bot` was designed as a mean-reversion pair-trading engine for European utility equities with
a *multi-layer risk architecture*: a z-score pair signal ($Z_{\text{entry}} = 2.4$, $Z_{\text{exit}} = 0.5$, hard stop
$3.8\sigma$), an Ornstein-Uhlenbeck (OU) half-life-coupled holding cap and decay stop, a microstructure spread guard
(Corwin-Schultz 2012 / EDGE 2024), a portfolio cap of three concurrent pairs, and two fundamental vetoes - the clean
spark spread (CSS) and a wind/solar weather veto. The premise was that physical energy-market information, published
before equity prices fully reflect it, could either generate or filter relative-value trades.

This paper documents what happened when each layer was subjected to falsification rather than optimisation.

### 1.2 Research question

Let $\mathcal{F}_\tau$ be the information set strictly published before the decision time $\tau$, let
$s_\tau \in \{-1, 0, +1\}$ be a position rule measurable with respect to $\mathcal{F}_\tau$, and let
$c_\tau$ be the full round-trip cost of executing it. The net trade return is

$$
r^{\text{net}}_{\tau} \;=\; s_\tau \, r^{\text{gross}}_{\tau \to \tau + h} \;-\; c_\tau .
$$

For each hypothesis family we test

$$
H_0:\; \mathbb{E}\!\left[r^{\text{net}}\right] \le 0 \qquad \text{vs.} \qquad H_1:\; \mathbb{E}\!\left[r^{\text{net}}\right] > 0 ,
$$

and we claim alpha only if (i) the gross effect is significant after multiplicity correction, (ii) the mean net
return is positive at the primary cost, (iii) the effect holds in both sub-periods and for both signal signs where
applicable, (iv) every leg is tradeable, and (v) for strategy-level trials the Deflated Sharpe Ratio (DSR) is at least
95 %. A PASS would only have qualified a pre-registered forward paper trial - never a live signal.

### 1.3 Contributions

1. **A leakage-proof data architecture** in which every observation carries its publication time, joins are strictly
   as-of, and a perturbation test proves that no decision depends on later data (§2).
2. **A pre-registration protocol** with SHA-256-frozen specifications, synthetic plumbing and power checks, a single
   real run per study and a rule-change ledger (§3.1), applied to six exploratory studies and the holdout trial.
3. **Joint negative evidence** across five economically distinct channels, with an explicit separation of
   *falsified*, *not proven* and *not testable* (§4.6).
4. **An economic account** of why the market clears these channels (§5) and a concrete agenda for the only
   directions that remain open (§6).

**Table 1.3 - Nomenclature: paper frontiers vs. repository modules**

| Paper | Repository name | Modules | `DOCUMENTATION.md` | Report |
|---|---|---|---|---|
| F1 | Hourly trials #1-#4; daily path D1-D4; holdout trial A1 | `research/walk_forward_decay_stop.py`, `analysis/daily_scanner.py`, `backtest/inner_walk_forward.py`, `backtest/holdout_trial.py` | §3, §4, §4a-§4e | trial register |
| F2 | Power lead-lag & event study; "Frontier 1" intraday post-auction impulse | `analysis/power_lead_lag_analysis.py`, `analysis/intraday_auction_impulse.py` | §4g, §4i | `POWER_LEAD_LAG_RESULTS.md`, `INTRADAY_IMPULSE_RESULTS.md` |
| F3 | CSS/CDS margin lead-lag; "Frontier 2" commodity futures spread engine | `analysis/clean_spark_spread.py`, `analysis/css_lead_lag_analysis.py`, `analysis/commodity_futures_engine.py` | §4h, §4j | `CLEAN_SPARK_SPREAD_RESULTS.md`, `COMMODITY_FUTURES_RESULTS.md` |
| F4 | "Frontier 3" renewable imbalance & grid shock engine | `data/imbalance_fetcher.py`, `analysis/renewable_imbalance_engine.py` | §4k | `RENEWABLE_IMBALANCE_RESULTS.md` |
| F5 | "Modul A" multi-factor feature store & LightGBM regime engine | `features/feature_store.py`, `analysis/ml_alpha_engine.py` | §4l | `ML_FEATURE_STORE_RESULTS.md` |

---

## 2. Data Architecture & Integrity Framework

### 2.1 The data ecosystem

All research data layers were rebuilt from scratch on the branch `feature/fundamental-power-signals` after the audit
of the legacy stack (§2.5). Each layer writes gitignored Parquet files plus a versioned `manifest.json` (SHA-256 per
file, content hash, request parameters without tokens, library versions, coverage and quality report); raw API answers
are cached so that re-runs pin the source vintage.

**Table 2.1 - Data layers**

| Layer | Source (module) | Coverage | Resolution | Availability rule | Verification |
|---|---|---|---|---|---|
| Equity EOD | Yahoo via `data/daily_fetcher.py` (split detection, exact total-return factor $C_t/(C_t + D_t)$) | 25 EUR names (+3 UK, +11 US, deactivated) 2014-01-02 → 2026-09-25; EUR calendar 3 242 days | daily | close 17:30 CET/CEST | immutable snapshots, SHA-256 manifest; local snapshot `581badda1f33b9ab` (exploratory studies); the holdout ran on the server's run-7 snapshot |
| Equity intraday | Yahoo 1h + official daily bars (`data/intraday_fetcher.py`) | 8 core generators (+EDPR, SLR, ERG) + EURO STOXX 50, 2024-09-30 → 2026-09-25, 497-508 sessions/name | 1h | bar end = min(start + 1 h, 17:30), stamps stored as delivered | merge-only vintage store; official O/C = daily snapshot to 0.000 bps |
| Day-ahead power | ENTSO-E A44 (`data/entsoe_fetcher.py`) | **10 bidding zones**, delivery 2014-01-01 → 2026-09-25 (111 623 h/zone; data from 2014-12-10 to 2015-01-05 depending on zone) | hourly (15-min MTU from 2025-10-01 averaged over complete hours) | published D−1 13:00 CET/CEST (gate closure 12:00) | identical to the cent vs. `entsoe-py` 0.8.1 on 20 zone-years + 15 zone-months |
| Gas | ICE Endex TTF month (Yahoo `TTF=F`, `data/commodity_fetcher.py`) | 2017-10-23 → 2026-09-25 | daily | settlement, 18:00 CET | roll windows neutralised (311 changes) |
| Carbon | SendeCO2 EUA (spot) | 2014 → 2026-09-25 | daily | 18:00 CET | ICAP cross-check: median abs. diff. 0.29 % over 3 116 days |
| Coal | API2 CIF ARA (Yahoo `MTF=F`, USD → EUR at the ECB fix) | 2014 → 2025-12-26 | daily | 20:30 CET | currency asserted per source |
| FX | ECB SDW `EXR.D.USD.EUR.SP00.A` | 2014 → 2026-09-25 | daily | 16:00 CET | - |
| Wind / solar | ENTSO-E A75 actual, A69 day-ahead (A01) and intraday (A40) forecasts (`data/imbalance_fetcher.py`) | DE, ES, FR, 2018-01-01 → 2026-09-25 (76 559 h/zone) | hourly | DA forecast D−1 18:00; actual MTU end + 1 h (Reg. (EU) 543/2013) | raw cache pins vintage 2026-09-28 |
| Weather | Open-Meteo **ERA5** (`data/weather_fetcher.py`), 14 metro points → 10 zones | 2012-01-01 → 2026-09-23 | daily | local day end + 1 h | population weights, never fitted |
| Benchmarks | EXH9.DE (STOXX Europe 600 Utilities ETF), EXSA.DE (STOXX Europe 600 ETF) | 2014 → 2026 | daily | close | return correlation EXSA.DE vs. `^STOXX` 0.993 |
| Futures grid | `data/futures_fetcher.py` (offline, from the verified stores) | 2 222 days 2017-10-23 → 2026-09-25 | daily | settlement | power leg flagged `tradeable = False` |
| Feature store | `features/feature_store.py` | 55 423 rows (2 223 signal days × live names), 37 features; 1.1 m zone-hours | decision T 17:15 CET | per-family strict as-of + staleness limit | perturbation look-ahead check |

**Table 2.2 - Universe and registered zone mapping** (registered in `data/power_zone_mapping.py` before any power
price was laid against an equity series)

| Zone | EIC (from → to) | Integrated generators | Renewables | Grids (`reference`, no direct DA exposure) | Grid / retail |
|---|---|---|---|---|---|
| DE_LU | DE-AT-LU `…A63L` → DE-LU `…A82H` (2018-09-30 22:00 UTC) | RWE.DE | - | - | EOAN.DE |
| AT | DE-AT-LU → `10YAT-APG------L` | VER.VI, EVN.VI | - | - | - |
| FR | `10YFR-RTE------C` | ENGI.PA | - | - | - |
| ES | `10YES-REE------0` | IBE.MC, ELE.MC, NTGY.MC | EDPR.LS, SLR.MC | RED.MC, ENG.MC | - |
| PT | `10YPT-REN------W` | EDP.LS | - | RENE.LS | - |
| IT_NORD | `10Y1001A1001A73I` | ENEL.MI, A2A.MI, IRE.MI, HER.MI | - | TRN.MI, SRG.MI, IG.MI | - |
| IT_CSUD | `10Y1001A1001A71M` | ACE.MI | - | - | - |
| IT_SUD | `10Y1001A1001A788` | - | ERG.MI | - | - |
| BE | `10YBE----------2` | - | - | ELI.BR | - |
| FI | `10YFI-1--------U` | FORTUM.HE | - | - | - |
| **Σ 25** | | **14** | **3** | **7** | **1** |

### 2.2 Event time versus publication time

Every datum $x$ carries an *event time* $e(x)$ (the delivery hour, the trading day it settles) and a *publication time*
$p(x)$ (the earliest moment a market participant could have used it). The point-in-time information set at decision
time $\tau$ and the as-of operator with staleness limit $\Delta_{\max}$ are

$$
\mathcal{F}_\tau = \{\, x : p(x) < \tau \,\}, \qquad
x^{\text{asof}}_\tau = x^{*}, \;\; x^{*} = \arg\max_{x \in \mathcal{F}_\tau} p(x) \;\; \text{s.t.} \;\; \tau - p(x^{*}) \le \Delta_{\max}.
$$

The inequality is strict: a value that becomes available exactly at $\tau$ is not used. A missing day yields `NaN`,
never yesterday's value (staleness limits: power = exactly delivery day T+1; imbalance = day T; weather ≤ 3 days;
commodities ≤ 5 days). Because the ENTSO-E API returns no historical publication time (`createdDateTime` is the
request time), publication times are derived from the regulatory schedule and are therefore *bounds*, not
measurements (§7).

**Table 2.3 - Publication schedule used for causal timing**

| Series | Event | Publication / availability | Consequence for the design |
|---|---|---|---|
| SDAC day-ahead price, delivery day D | hour of D | gate closure D−1 12:00, results by D−1 13:00 CET/CEST (DST-aware) | A signal day T is valid only if the next trading day is the next calendar day: **Fridays and pre-holidays are excluded** (2 565 of 3 242 grid days, 79 %) |
| TTF / EUA settlement | trading day t | 18:00 CET/CEST | fuel for delivery day D = settlement of the last trading day *before* the auction day |
| API2 coal (USD) | trading day t | 20:30 CET; FX at the ECB 14:15 fix (available 16:00) | same-day conversion, explicit, no USD ETF |
| Wind/solar DA forecast (A69-A01) | hour of D | D−1 18:00 (Art. 14(1)(d) Reg. 543/2013) | usable for day-D windows only |
| Actual generation (A75) | MTU | MTU end + 1 h (Art. 16(1)(b)) | window 08-12 known 13:00, window 12-16 known 17:00 |
| ERA5 temperature | local day d | local day end + 1 h | reanalysis, not a real-time vintage (§7) |
| Equity close | day T | 17:30 CET/CEST closing auction | ML decision time T 17:15 (15 min before the auction) |

### 2.3 Frozen specifications

Each study defines its full specification - universe, signal, windows, costs, inference, verdict rule - as a code
constant `SPEC`, hashes it, and pins the hash in a unit test (`test_specification_is_frozen`). The commit carrying the
specification precedes the first run on the real target; any later change is a new version and a new study.

**Table 2.4 - Frozen specification register**

| Study | Specification | SHA-256 (prefix) | Pre-registration commit | Result commit |
|---|---|---|---|---|
| Daily pair scanner (F1) | spec v3.1 (`SCANNER_SPEC_VERSION`, rule change #9) + cost lock #14 | - (versioned constants) | `ac768ce` / `0d157e2` | holdout run on `7909ff8`; lock `752ed9f` |
| Power lead-lag (F2) | `v1-2026-09-27` | `bfe26bddfadb1e8c` | `e52f40a` | `b4d4f19` |
| Intraday post-auction impulse (F2) | `intraday-v1-2026-09-27` | `cfe622f339e8` | `9abe9bd` | `7f3957d` |
| CSS/CDS margin lead-lag (F3) | `css-v1-2026-09-27` | `1fd913df3a5108dc` | `8e1b2db` | `1ca8379` |
| Commodity futures spreads (F3) | `futures-v1-2026-09-27` | `160a46aaf721` | `7ecc8fd` | `3dbe241` |
| Renewable imbalance (F4) | `imbalance-v1-2026-09-28` | `7f7d67322393` | `d43cdf3` | `ce8d672` |
| ML engine (F5) | `ml-v1-2026-09-29` | `709d70e146318279` | `f9b6fce` | `404701a` |
| Feature store (F5) | `features-v1-2026-09-29` | `2c9c4f9685a22d12` | `f9b6fce` | `404701a` |

### 2.4 Verification layers

1. **Row-level hard validation.** Every loader raises a typed error (`PowerPriceDataError`, `LeadLagDataError`,
   `MarginDataError`, `ImpulseDataError`, `ImbalanceStudyError`, `FeatureLeakageError`) on schema drift, grid gaps,
   inconsistent quality flags or any value retrieved before its publication bound.
2. **Perturbation look-ahead test.** For a cut time $c$, every input with $p(x) \ge c$ is scrambled and the panel is
   rebuilt; all rows decided before $c$ must remain bit-identical. On real data (cuts 2021-03-10 14:00 and
   2024-11-06 16:20 UTC) 20 116 and 43 564 earlier rows were identical while 99.97 % and 100 % of later rows changed.
   During development the check caught a defect in its own perturbation (a 0.01 shift of every commodity price) -
   fixed before the freeze.
3. **Independent recomputation.** For every exploratory study the headline numbers were recomputed with separate code
   directly from the Parquet files (e.g. all 1 503 intraday trades identical to < 10⁻⁸ bps; ML HOLD IC identical to 8
   decimals; futures net P&L identical to the cent). For the holdout trial the reported DSR was checked for consistency
   against the repository's DSR code (normal moments: 8.9 % vs. 9.0 % reported).
4. **Mutation testing.** The test module of every exploratory study and data layer was mutation-checked (8-22
   targeted mutations each - entry before publication, moving averages including the target day, Fridays as signal
   days, FTT on day trades, unpurged folds, regime thresholds from the full sample, …); every mutation fails the suite.
   The key safeguards of the daily path (bounded holdout unlock, registration before display, trial-count check, FTT
   registry, holdout lock) were mutation-checked individually. The final suite: **549 tests passed**.

**Table 2.5 - Data-quality findings that would have biased results had they gone unnoticed**

| Finding | Effect if ignored | Treatment |
|---|---|---|
| ENTSO-E country EIC `10Y1001A1001A83F` and Italian control area return no A44 prices; DE-AT-LU → DE-LU split on 2018-09-30 | silent gaps / wrong zone | EIC segments per date; Italy → `IT_NORD` reference zone |
| DE-LU documents carry a second, local 15-min auction (sequence 2), e.g. 74.93 vs. SDAC 30.59 EUR/MWh | mixed auction prices | SDAC (sequence 1) only; 2 917 DE-LU and 2 827 AT series dropped |
| No ENTSO-E DA prices for (almost all of) 2014 | invented history | stored as `NaN`, no substitutes |
| `TTF=F` is spliced at expiry (+11.7 … +31.7 % jumps in 2019) | a mean-reversion backtest books the curve's contango as P&L (+112 log-% cumulated) | calendar roll windows neutralised |
| SendeCO2 is spot, not the December future (carry saw-tooth to −3.3 %) | spurious carry | documented proxy, carry not modelled |
| No free EUR daily TTF before 2017-10 (EGSI, the project specification, never available) | CSS 2014-2017 unavailable | `NaN`; no proxies |
| VER.VI stamps 1h bars at hh:55; EDP.LS lacks its first hour; the last 1h bar lacks the closing auction for 6 of the 8 core names (Xetra, BME, Euronext Paris, Borsa Italiana, Wiener Börse; median gap 11-15 bps) | misaligned pairs, wrong exits | bars stored as delivered; session open/close from official daily bars |
| A75 generation documents contain consumption series; the DE-LU zone has A75 only from 2018-10 | double counting / break | generation series only; `DE_LU` = Germany (LU < 1 %) |
| ERA5 is a reanalysis | real-time availability overstated | documented limitation (§7) |

### 2.5 Lesson zero: the audit of the legacy stack

Before the rebuild, a full audit of 160 commits, all refs, the stash and unreachable objects
(`docs/FUNDAMENTAL_AUDIT.md`) established that **no historical fundamental data had ever been persisted** and that the
fundamental layer had never been tested on real data. The findings define the integrity standard of this paper:

| Legacy finding | Consequence |
|---|---|
| The only "lag" between power and gas in the project history was implanted into **synthetic** mock data (commit `f69afe2`, "Fix zero trade issue by introducing price-lag in mock data") | the best grid point of the legacy optimisation, **Sharpe 15.23**, measured only what the generator had put in - discarded |
| Live telemetry 18-25 Sep 2026: 1 597 signals on 45 pairs, all `HOLD`, **0 vetoes** | the fundamental vetoes never fired in operation |
| Live CSS without CO₂ term (factor 0.35 set, no CO₂ series passed); one zone (DE-LU) for every pair; TTF future instead of EGSI spot | the veto did not measure what the specification described |
| "EUA" series was KRBN (a USD ETF); `CFI.F` "normalised" by ÷3; constants 35/65/70 EUR as fallbacks | unit and currency errors |
| `ffill().bfill()` and backward-filled rolling means | future prices copied into the past |
| Daily aggregation in UTC | 2/24 h of the next (CEST) delivery day leaked into day D |
| TTF settlement stamped 00:00 UTC | ≈ 17 h look-ahead in the dashboard CSS |
| Weather-veto backtest used realised weather as a perfect 48 h forecast | look-ahead by construction |

Twelve legacy modules were restored verbatim into a quarantine package (`src/legacy_fundamentals/`, provenance-hashed,
AST-enforced: no import from live or research code). Every research number in this paper comes from the rebuilt
layers.

---

## 3. Empirical Methodology & Statistical Guards

### 3.1 Pre-registration protocol

Every exploratory study followed the same seven steps; strategy-level evaluations additionally followed the DSR
trial protocol.

1. **Specify** the universe, signals, windows, costs, inference and verdict rule as a frozen `SPEC` (§2.3).
2. **Commit** it before the first contact with the real target (equity returns, or real prices for the futures study).
3. **Plumbing run** on synthetic targets on the real calendar and the real fundamental data - e.g. 30 seeds for the
   intraday study (pooled t mean 0.09, sd 0.83, 0/30 with |t| > 1.96); 0/500 BH discoveries and 5.4 % nominal hits for
   the lead-lag study.
4. **Power check** with injected effects of known size (Table 3.6) - so that a FAIL can be classified as *falsified*
   or *underpowered*.
5. **Exactly one real run.** Afterwards only renderers and legends may change - never a number, threshold, window,
   feature set or cost. (Disclosed exception: the first ML start was killed by a container restart before any result
   was printed and was re-run on the identical commit with fixed seeds.)
6. **Count every test** as prior exploration for any future registration that uses the same material.
7. **Registered trials** (strategy level) are written to `data/dsr_trial_log.json` *before* the result is displayed
   (fail-closed: if registration fails, nothing is shown) and increase $N$ for every later trial. Exploratory
   studies do not register, but report an informational DSR at an inflated $N$ (6, 11, 14 or 30).

The daily pair path additionally kept a **rule-change ledger** (#0-#15 in `DOCUMENTATION.md` §4d): every change
records trigger, content and commit, and every change made after seeing a validation result is counted as another
*look* at the same window. By the time the holdout was opened, the EUR validation window 2017-2019 had been looked at
eight times - which is why the holdout, not the development gates, was binding.

### 3.2 Sample splitting and cross-validation

**Chronological split with embargo.** For a sample $[t_0, t_1]$, split point $t_s$ and maximum holding period $h$:

$$
\text{TRAIN} = [t_0,\, t_s], \qquad \text{TEST} = [t_s + h_e,\, t_1], \qquad h_e = \max(\text{holding period}) .
$$

The embargo removes test observations whose label could overlap a training position (López de Prado 2018). All
selection and calibration - pair lists, $\beta$, OU half-lives, window $W^{*}$, regime thresholds - uses TRAIN only.

**Purged k-fold (López de Prado 2018, §7.4).** For test block $B_k = [a_k, b_k]$ and label horizon $[t_i, t_i + h]$
the training set is

$$
\mathcal{T}_k = \bigl\{\, i \;:\; [t_i,\, t_i + h] \cap [a_k,\, b_k] = \varnothing \;\;\wedge\;\; t_i \notin (b_k,\, b_k + h_e] \,\bigr\},
$$

used with $k = 5$ and a 20-day embargo in the ML study (training on both sides of the block).

**Purged group time-series split.** Five folds, training on strictly earlier dates only, gap of 21 grid days.

**Walk-forward.** Expanding window, four blocks, 21-day gap (ML HOLD); annual refit at year-end with trading in the
following year (daily inner walk-forward 2017-2019; holdout refits 2019-2025).

**Single-use holdout.** The daily path pre-registered DEV = 2014-01-01 → 2019-12-31 and HOLDOUT = 2020-01-01 →
snapshot end. The scanner refuses any window ending after `DEV_END` unless a bounded `HoldoutUnlock` created by the
trial itself is passed; after the trial the holdout was locked in code (`HOLDOUT_CONSUMED`, pre-flight exit 8).

No random cross-validation is used anywhere (AST-tested: no `KFold`, `shuffle` or early stopping in the ML module).

**Table 3.1 - Splits by study**

| Study | Development / TRAIN | Embargo | Test / HOLD | Selection on |
|---|---|---|---|---|
| F1 hourly trials #3/#4 | 2024-05-06 → 2025-10-02 (3 550 bars) | = holding cap (195 h in #3) | 2025-10-10 (#4: 10-30) → 2026-09-25 (T = 237-251 days) | TRAIN |
| F1 daily path | DEV 2014-2019 (inner WF: refit 2016/17/18, trade 2017/18/19) | annual refit | HOLDOUT 2020-01-01 → snapshot end (≈ 6.7 years; T ≈ 1 700) | expanding window per refit |
| F2 power lead-lag | none (single measurement, no parameters) | - | 2015-2026 full sample, sub-periods 2015-19 / 2020-26 | - |
| F3 margin lead-lag | none (single measurement, no parameters) | - | CSS from 2017-11-21, CDS 2015-02-03 → 2025-12-29; sub-periods 2017-19 / 2020-26 | - |
| F2 intraday | none (single measurement) | - | 2024-09-30 → 2026-09-25 | - |
| F3 futures | 2018-01-02 → 2023-03-28 (60 %) | 121 grid days | 2023-09-25 → 2026-09-25 | TRAIN ($W^{*}$, $\beta$, $t_{1/2}$) |
| F4 imbalance | none; causal 60-day z | - | EOD 2018-2026, 1h 2024-2026 | - |
| F5 ML | DEV 2018-01-02 → 2023-03-27 (1 323 days, 60 %) | 20 days | HOLD 2023-04-27 → 2026-09-24 (862 days) | DEV only; verdicts on HOLD only |

### 3.3 Inference

- **HAC standard errors.** Newey-West with 5 lags (F2 studies, with Wilcoxon tests as a non-parametric check). During
  the pre-freeze plumbing of F4 a synthetic null produced $t = 5.6$ on 13 dates (negative sample autocorrelation
  shrinking the NW variance), so the rule was tightened *before* any real return was seen, and used in F4 and F5:
  $\widehat{SE} = \max(\widehat{SE}_{\text{NW}}, \widehat{SE}_{\text{iid}})$ with a Student-t reference on
  $n_{\text{dates}} - 1$ degrees of freedom.
- **Clustering.** Event studies and impulse tests average first per signal date (cluster = date), so simultaneous
  events in one market do not count as independent evidence. Pooled panel correlations use Driscoll-Kraay errors.
- **Event-study model.** Market model on an estimation window $[-260, -11]$ (≥ 120 observations) against an
  equal-weighted *leave-region-out* benchmark (the EUR sleeve outside the event's power region), so that the
  benchmark cannot absorb the event; constant-mean model as sensitivity.
- **Rotation null (ML).** The complete date × ticker target matrix is circularly shifted by ≥ 60 days - preserving its
  cross-sectional and serial dependence - and the full walk-forward is re-estimated, 200 times.
- **Max-statistic FWER (SHAP).** Importance $I_j$ of feature $j$ is normalised by its own null mean and compared with
  the maximum over all features in each of 50 null refits $b$ (Westfall & Young 1993):
  $p^{\text{FWER}}_j = \Pr_b\bigl(\max_k \tilde I^{(b)}_k \ge \tilde I_j\bigr)$. A marginal 95 %-quantile rule would flag
  ≈ 2 of 37 features and ≈ 33 of 666 pairs by chance alone.
- **Sampling error of Sharpe ratios** (Lo 2002), with $Y$ years of daily returns:
  $\operatorname{SE}(\widehat{SR}_{\text{ann}}) \approx \sqrt{(1 + \widehat{SR}^2/2)/Y}$ - ≈ 0.67 for a Sharpe of 0.85
  over three years, which makes a development gate of "Sharpe > 0.8" statistically uninformative.

### 3.4 Multiple-testing correction: Benjamini-Hochberg

For $m$ hypotheses with ordered p-values $p_{(1)} \le \dots \le p_{(m)}$ and target false-discovery rate $q$
(Benjamini & Hochberg 1995):

$$
k^{*} = \max\Bigl\{ k : p_{(k)} \le \tfrac{k}{m}\, q \Bigr\}, \qquad \text{reject } H_{(1)}, \dots, H_{(k^{*})} .
$$

The BH-adjusted p-value $p^{\text{BH}}_{(k)} = \min_{j \ge k} \min\bigl(1, \tfrac{m}{j} p_{(j)}\bigr)$ is the smallest
$q$ at which the hypothesis would be rejected; it is reported throughout as $p_{\text{BH}}$.

Pair selection uses Engle-Granger tests in both directions with a Bonferroni-valid "better direction":
$p = \min\bigl(1,\, 2\min(p_{A\mid B},\, p_{B\mid A})\bigr)$ - under $H_0$ the plain minimum produced ≈ 8 % false
positives in simulation, the Bonferroni form ≈ 4 %.

**Table 3.2 - BH families**

| Application | Family | $m$ | $q$ |
|---|---|---|---|
| F1 scanner stage 2 | within-group EUR pairs per currency sleeve | 45-85 per fold | 0.25 |
| F2 lead-lag, cross-correlation | per signal × return type (25 tickers × 5 lags) | 125 | 0.05 |
| F2 intraday | per ticker × sign | 14 tests | 0.05 |
| F3 margin lead-lag | per signal × return type, hypothesis lags 1-3 and diagnostic lags −1/0 separately | 240 + 160 | 0.05 |
| F4 imbalance | one family per return type (5 group × type hypotheses + 12 links × 8 cells, ≥ 10 trades) | 136 + 136 | 0.05 |
| F5 regimes | 9 regimes × 3 exposure groups | 27 | 0.05 |

### 3.5 Probabilistic and Deflated Sharpe Ratio

For $T$ per-period (daily) returns with estimated Sharpe ratio $\widehat{SR}$, skewness $\hat\gamma_3$ and kurtosis
$\hat\gamma_4$, the Probabilistic Sharpe Ratio against a benchmark $SR^{*}$ is (Bailey & López de Prado 2012)

$$
\operatorname{PSR}(SR^{*}) \;=\; \Phi\!\left( \frac{(\widehat{SR} - SR^{*})\,\sqrt{T-1}}{\sqrt{1 - \hat\gamma_3\,\widehat{SR} + \frac{\hat\gamma_4 - 1}{4}\,\widehat{SR}^{2}}} \right).
$$

The Deflated Sharpe Ratio sets the benchmark to the expected maximum Sharpe of $N$ independent trials under the null
(Bailey & López de Prado 2014), with $\gamma_E \approx 0.5772$ the Euler-Mascheroni constant:

$$
\operatorname{DSR} = \operatorname{PSR}(SR_0), \qquad
SR_0 = \sqrt{\mathbb{V}[\widehat{SR}_n]}\;\Bigl[(1-\gamma_E)\,\Phi^{-1}\!\bigl(1 - \tfrac{1}{N}\bigr) + \gamma_E\,\Phi^{-1}\!\bigl(1 - \tfrac{1}{N e}\bigr)\Bigr].
$$

$N$ is the number of entries in the trial log including the current one. For the holdout trial
$\mathbb{V}[\widehat{SR}_n] = 1/(T-1)$ (the registered hourly trials ran on other data, so their dispersion is not
used); the futures study uses $\max\bigl(\text{cross-variant variance}, 1/(T-1)\bigr)$. The pass criterion is
$\operatorname{DSR} \ge 0.95$.

**Worked example - holdout trial A1.** $\widehat{SR}_{\text{ann}} = -0.06$, $T \approx 1\,697$, $N = 5$. Then
$\sqrt{1/(T-1)} = 0.0243$, the bracket equals $0.4228 \cdot 0.8416 + 0.5772 \cdot 1.449 = 1.192$, so
$SR_0 = 0.0290$ per day ($0.46$ annualised). With normal moments
$z = (-0.0038 - 0.0290)\sqrt{1\,696} \approx -1.35$ and $\operatorname{DSR} \approx 8.9\,\%$ (9.0 % reported with the
realised moments). The hurdle for $\operatorname{DSR} \ge 95\,\%$ is $\widehat{SR}_{\text{ann}} \ge 1.09$. Even without
deflation the trial fails: $\operatorname{PSR}(0) \approx 44\,\%$.

**Table 3.3 - Annualised out-of-sample Sharpe ratio required for DSR ≥ 95 %** (normal returns, variance floor $1/(T-1)$)

| $N$ | $T$ = 237 | 500 | 750 | 1 000 | 1 250 | ≈ 1 700 |
|---|---|---|---|---|---|---|
| 4 | 2.80 | 1.92 | 1.57 | 1.36 | 1.21 | - |
| 5 | 2.95 | 2.02 | 1.65 | 1.43 | 1.28 | 1.09 |
| 6 | 3.06 | 2.10 | 1.71 | 1.48 | 1.32 | - |

The table explains why short intraday samples cannot validate modest edges: with $T = 237$ days a strategy needs an
out-of-sample Sharpe near 3.

### 3.6 Execution-reality cost model

**Table 3.4 - Cost components by study type**

| Component | Daily pair engine (F1) | Single-name EOD / 1h studies (F2, F4, F5) | Commodity futures (F3) |
|---|---|---|---|
| Spread | ½ Corwin-Schultz spread per leg at entry and exit (causal 21-bar median) | 35 bps per round trip (project band 30-40 bps); EDGE sensitivity on 1h bars | 2 bps per leg and round trip (sensitivity 0 / 2 / 5 / 10 / 25 bps) |
| Commission | 2.50 EUR × 4 orders at 10 000 EUR gross | 2 × 2.50 EUR at 5 000 EUR = 10 bps (2 500 / 10 000 EUR as sensitivity) | 1.25 EUR per lot, leg and fill (TTF 730 MWh, EUA/coal 1 000 t) |
| Borrow | 50 bps p.a. on the short leg | not modelled | - |
| Transaction tax | ES / FR / IT FTT and UK SDRT, date-exact at settlement (Table 3.5) | FTT on overnight purchases only (ES/FR/IT tax the net daily purchase, so day trades are untaxed) | none |
| Fill | signal at close t → fill at close t+1 | E1 = first 1h open ≥ 13:00; exits at official auction prices | next settlement |
| Extra | stage-6 hurdle: target profit ≥ 3 × max(8 bps, round-trip cost) | ML regime trades: ETF hedge leg +15 bps | roll windows neutralised |

**Table 3.5 - Financial transaction taxes (cost lock #14, fixed before the holdout)**

| Tax | Scope | Rate by settlement date | Legal basis |
|---|---|---|---|
| ES FTT | purchases of NTGY.MC, ENG.MC, RED.MC, ELE.MC, IBE.MC, SLR.MC (FER.MC until 2023-06-16) | **0.20 %** from 2021-01-16 (trade date ≥ 2021-01-14 at T+2) | Ley 5/2020 |
| FR FTT | every `.PA` purchase (issuers > 1 bn EUR) | 0.20 % to 2016 · **0.30 %** from 2017-01-01 · **0.40 %** from 2025-04-01 | art. 235 ter ZD CGI; loi 2016-1917; loi 2025-127 art. 98 |
| IT FTT | every `.MI` purchase, on-exchange rate | 0.12 % (2013) · **0.10 %** 2014-2025 · **0.20 %** from 2026-01-01 | L. 228/2012; L. 199/2025 (Legge di bilancio 2026) |
| UK SDRT | every `.L` purchase (deactivated UK sleeve) | 0.50 % | - |

The effective FTT range across the EUR universe is therefore **0.10-0.40 % per taxed purchase leg**. A relative-value
book pays it twice per round trip on a tax-country pair: on the long leg at entry and on the short leg at the cover.
Stage 6 of the scanner prices the tax per round trip as

$$
\tau_{\text{bps}} = 10^{4}\,\frac{r_{\text{dep}} + \beta\, r_{\text{hedge}}}{1 + \beta},
$$

at the highest rate over the year after the refit, counting only laws enacted by the window end (no look-ahead on tax
law; a rate step ends only once its successor is enacted).

**Spread estimators.** Corwin & Schultz (2012) estimate the effective spread from two consecutive high-low ranges:

$$
\beta_t = \Bigl[\ln\tfrac{H_t}{L_t}\Bigr]^2 + \Bigl[\ln\tfrac{H_{t+1}}{L_{t+1}}\Bigr]^2,\quad
\gamma_t = \Bigl[\ln\tfrac{\max(H_t, H_{t+1})}{\min(L_t, L_{t+1})}\Bigr]^2,\quad
\alpha_t = \frac{\sqrt{2\beta_t} - \sqrt{\beta_t}}{3 - 2\sqrt 2} - \sqrt{\frac{\gamma_t}{3 - 2\sqrt 2}},\quad
S_t = \frac{2\,(e^{\alpha_t} - 1)}{1 + e^{\alpha_t}} .
$$

EDGE (Ardia, Guidotti & Kroencke 2024) combines open-high-low-close moment conditions efficiently and is unbiased
under discrete, infrequent trading. On the 1h bars EDGE gives **2.4-4.6 bps** for the liquid core generators (VER.VI
13.4 bps) - far below the 30-40 bps project reference. No verdict depends on this (§5.5), but any future intraday cost
model must be calibrated on quote data rather than on bar estimators (§6).

**Round-trip hurdles used in this paper.** Single name: 35 bps spread + 10 bps commission = **45 bps**, plus FTT on
overnight purchases. Pair: two legs × 30-40 bps = **60-80 bps**, plus commissions, borrow and FTT on up to two taxed
purchases.

### 3.7 Verdict taxonomy and statistical power

| Class | Definition |
|---|---|
| **PASS** | all pre-registered criteria met - qualifies only a pre-registered forward paper trial ($N \ge 6$) |
| **FAIL - falsified** | point estimate ≤ 0 in trade direction, or the upper 95 % confidence bound lies below the cost hurdle |
| **FAIL - not proven** | criteria missed, but the confidence interval still contains an economically relevant effect |
| **Not testable** | the data required for a fair test do not exist in the repository |

**Table 3.6 - Power checks run before each freeze** (synthetic targets / prices on the real calendar and real signals)

| Study | Null (martingale / noise) | Injected effect → detection |
|---|---|---|
| F1 holdout A1 | - | if the DEV Sharpe 0.85-0.90 were true: P(holdout Sharpe ≥ 1.09) ≈ 30-34 % (registered as knowingly underpowered) |
| F2 intraday | 30 seeds: 0/30 with \|t\| > 1.96 | realised 95 % CI ±6.1 bps excludes every cost-covering effect |
| F3 futures | 0/20 PASS | tradeable OU edge (t½ 5 d, sd 8 %, median TEST Sharpe 1.82) → 3/20 PASS; DSR hurdle at N = 14 ≈ Sharpe 2.4 |
| F4 imbalance | 0/250 verdicts, 0 BH discoveries | +60 bps on T+1 (15 bps above the round trip) → 72 % of verdicts PASS; +100 bps → every EOD verdict |
| F5 ML | 0 verdicts, 0 informative features, 0 regimes | IC ≈ 0.012 → 2/5 seeds; IC ≈ 0.05 → 5/5 seeds |

---

## 4. The Five Frontiers of Equilibrium

### 4.1 Frontier 1 - Statistical Arbitrage & Pair Trading: Regime Breaks and FTT Decay

**Hypothesis H1.** Cointegrated pairs of European utilities revert quickly and reliably enough out of sample to pay a
pair round trip including FTT.

**Model.** For a pair $(A, B)$ with training estimates $(\alpha, \beta)$:

$$
s_t = \ln P_{A,t} - \beta \ln P_{B,t} - \alpha, \qquad
ds_t = \kappa(\mu - s_t)\,dt + \sigma\, dW_t, \qquad
s_t = a + \phi\, s_{t-1} + \varepsilon_t \;\Rightarrow\; t_{1/2} = -\frac{\ln 2}{\ln \phi} .
$$

The signal is $z_t = (s_t - \mu_W)/\sigma_W$ over a dynamic window $W = \max(20, \lceil 10\, t_{1/2} \rceil)$ (daily),
or, in the *frozen* exit frame, $Z^{\text{frozen}}_t = (s_t - \mu_{\text{entry}})/\sigma_{\text{entry}}$. Rules
(`strategies/pair_rules.py`, identical for live and backtest): entry at $2.4 \le |z| < 3.8$, reversal at
$|z| \le 0.5$, direction-aware hard stop at $3.8$, time stop after $\lceil 2\, t_{1/2} \rceil$ bars, decay stop
$|Z(t)| \ge \gamma |Z_{\text{entry}}|$ after $T_{\text{decay}}$ (kept disabled until validated). Sizing is
$\beta$-neutral with gross $G$: $N_A = G/(1 + \beta)$, $N_B = \beta G/(1 + \beta)$. Portfolio: at most 3 pairs, slots
by $|z|$ descending, at most 2 pairs per ticker.

#### 4.1.1 Hourly engine: registered trials #1-#4 (Yahoo 1h, 2024-2026)

| # | Date | Hypothesis / configuration | Data grid | OOS result | DSR | Verdict |
|---|---|---|---|---|---|---|
| 1 | 2026-09-22 | holding cap 532 h vs. 48 h baseline | unaligned (VER.VI hh:55) | - | - | rejected |
| 2 | 2026-09-26 | holding cap 433 h (intended 2.5 t½; see defect 5) | unaligned | Sharpe −0.70 | 4.6 % | rejected; contaminated for VER.VI pairs |
| 3 | 2026-09-26 | decay off, spread guard W = 6 / 8 bps, rolling exit, cap 195 h | aligned, 5 918 bars | Sharpe +0.74, 12 trades, +333 EUR (one trade +191 EUR) | 45.3 % | rejected |
| 4 | 2026-09-26 | frozen exit frame, cap 676 h (2.5 t½ wall clock), W = 6 / 8 bps | aligned; OOS T = 237 | Sharpe +0.11, 10 trades from 438 candidates (423 spread vetoes), +65 EUR | 17.1 % (PSR 54 %) | rejected |

Post-mortem diagnostics on the training data (no trial) identified four structural defects:

1. **Bar misalignment.** VER.VI stamps bars at hh:55; on the unaligned grid every VER.VI pair mixed prices ≈ 55 min
   apart and its spread estimate always carried a forward-filled leg - the root cause of 100 % spread vetoes in #1/#2.
2. **β-mismatch.** Pairs were selected by Engle-Granger on price *levels* but the traded series was the ratio $A/B$
   (implicit $\beta = 1$). Since $\ln(A/B) = s_t + (\beta - 1)\ln B$, the traded series contains an I(1) term whenever
   $\beta \ne 1$. For 3 of 4 selected pairs the ratio was non-stationary on TRAIN (ADF p 0.78-0.91; half-lives
   3 400-7 500 h against a 676 h cap). All three VER.VI pairs had **negative** $\beta$ - trend coincidence accepted as
   cointegration; the "spread" was a long/long portfolio.
3. **Mean-drift trap.** In the rolling frame 19 of 27 time-stopped trades (70 %) *appeared* to converge ($|Z|$ 2.90 →
   1.34) while in the entry frame they had diverged (2.90 → 3.62).
4. **Z-window too short.** A 168-bar window equals only 1.7-2.6 half-lives. Simulated OU paths give a median
   $\sigma_{\text{roll}}/\sigma_\infty$ of 0.48-0.57, so $Z_{\text{entry}} = 2.4$ corresponds to only ≈ 1.2-1.4
   $\sigma_\infty$ and the frozen 3.8 stop sits ≈ 0.7 $\sigma_\infty$ further out - ordinary OU noise, which explains
   hard-stop shares of 60-64 %.
5. **Unit error.** Trials #2/#3 used the OU half-life measured in *bars* as *hours*, so the intended holding cap of
   2.5 t½ was effectively ≈ 0.7-1.4 t½ (corrected to wall-clock hours in script v3, trial #4).

*Source of the trial table and the post-mortem figures: the project's trial register (server runs 2026-09-22/26); the
repository copy of the trial log contains only the entries of #1 and #2.*

The hourly sample (730 days of Yahoo history) also capped power: with $T \approx 237$ days the required Sharpe for
DSR ≥ 95 % is ≈ 3 (Table 3.3). The research moved to daily data with ≥ 10 years of history.

#### 4.1.2 Daily research path: seven-stage scanner and inner walk-forward (DEV 2014-2019)

**Table 4.1 - Frozen scanner specification v3.1**

| Stage | Rule |
|---|---|
| 0 | data coverage ≥ 95 % of the currency-sleeve calendar; median traded value ≥ 2 m EUR |
| 1 | Engle-Granger both directions on log prices, $p = \min(1, 2\min(p_{A\mid B}, p_{B\mid A}))$ |
| 2 | Benjamini-Hochberg, $q = 0.25$, per currency sleeve |
| 3 | $\beta \in (0.4, 2.2)$ |
| 4 | $\beta$ stability: three sub-window betas within ±45 % of the full-window $\beta$ |
| 5 | AR(1) half-life $t_{1/2} \in [3, 40]$ days |
| 6 | target profit at $Z_{\text{entry}} = 2.4$ ≥ 3 × max(8 bps, CS spread + commission + borrow + FTT) |
| 7 | at most 2 pairs per ticker |

**Table 4.2 - Inner walk-forward runs (refit 2016/17/18, trading 2017/18/19)**

| Run | Scanner | Test space | Entry | Trades | Net P&L | Key result |
|---|---|---|---|---|---|---|
| 1 | v1 | within-group | 2.4 | 6 | +88 EUR / trade | Sharpe 0.48, win rate 83.3 % → G4 ❌, G5 ❌ |
| 2 | v1 | cross-group | 2.0 | 11 | +30 EUR / trade | costs 32.1 % of gross P&L |
| 3 | v2 | cross-group | 2.4 | - | - | β relaxation inert; BH over m = 153 blocks |
| 4 | v3 (q 0.35) | within-group | 2.4 | - | - | EDP.LS/NTGY.MC +800.49 EUR; EDP.LS/ENEL.MI −377.84 EUR |
| 5 | v3.1 | within-group | 2.1 | - | - | EDP.LS/NTGY.MC swings to −957 EUR for a 0.3σ entry change |
| **5b** | v3.1 | within-group | 2.4 | **9** | **+1 329.57 EUR** (+147.73 / trade) | Sharpe ≈ 0.85-0.90 → G4 ✅, **G5 ❌** (9 < 30), G6 ✅ |
| 6 | v3.1 + UK | EUR + GBP | 2.4 | 9 (EUR) | +1 329.57 EUR | UK sleeve: 0 pairs |
| **7** | v3.1 + US | EUR + GBP + USD | 2.4 | **32** | +683.50 EUR | **USD sleeve: 23 trades, −646.07 EUR, win rate 39.1 %**; portfolio Sharpe 0.28 → **G4 ❌** |

Three results of the development phase matter for the interpretation:

- **Breadth, not thresholds, was binding.** With spec v3.1 the 25-name EUR universe (18-19 names pass stage 0) yields
  exactly two pairs per fold - EDP.LS/NTGY.MC and ENG.MC/RED.MC, both Iberian. Every other pair fails stage 2 (no
  cointegration evidence after BH) or stage 4 ($\beta$ drift of 49-133 % between sub-windows); a
  pre-registered grid of relaxations of stages 3, 5 and 6 changed not a single pair. At ≈ 1.5 trades per pair-year the
  trade-count gate G5 (≥ 30 trades) needed seven pairs in every fold.
- **The only first-look test of the selection method failed.** The USD sleeve (11 US utilities) was the one universe
  on which spec v3.1 had not been tuned. It selected pairs with BH-adjusted p-values of 0.05-0.24 and lost −28.09 EUR
  per trade. This is evidence against the method (Engle-Granger + BH on expanding daily windows), not only against US
  utilities.
- **Researcher degrees of freedom were logged, not hidden.** Sixteen ledger entries (#0-#15) were recorded with
  trigger and commit; the EUR validation window was looked at eight times. With a Sharpe SE of ≈ 0.67 over three years, a
  DEV Sharpe of 0.85-0.90 is indistinguishable from the 0.8 gate - and from zero.

#### 4.1.3 Holdout trial A1 (registered as trial N = 5)

Pre-registered in rule changes #11/#13 before any holdout contact: annual refit of the frozen v3.1 scanner at every
year-end 2019-2025 on the expanding window, trading year 2020-2026, entry 2.4, 20 000 EUR capital base, full cost
matrix including ES/IT/FR FTT (cost lock #14). Binding criterion: DSR ≥ 95 %.

**Table 4.3 - Holdout A1 versus development reference**

| | Holdout A1, 2020-01-01 → snapshot end (≈ 6.7 years) | DEV reference, run 5b (2017-2019) | Pre-registered expectation / criterion |
|---|---|---|---|
| Trades | **7** (≈ 1.0 per year) | 9 (3.0 per year) | ≈ 20; G5 ≥ 50 (informative) → ❌ |
| Net P&L | **−125.22 EUR** (−0.63 % on 20 000 EUR) | +1 329.57 EUR (+6.65 %) | - |
| Net per trade | −17.89 EUR | +147.73 EUR | - |
| Sharpe (annualised, net daily MtM) | **−0.06** | ≈ 0.85-0.90 | ≥ 1.09 for DSR ≥ 95 % |
| PSR (N = 1) | ≈ 44 % | - | - |
| **DSR (N = 5)** | **9.0 %** | - | ≥ 95 % → **FAIL** |

**Why it failed - regime breaks.** The anchor pair EDP.LS/NTGY.MC, ≈ 60 % of the DEV net P&L, passed the frozen
scanner in *no* holdout refit - including the 2019 year-end refit, whose window 2014-2019 contains no holdout data.
One additional development year was enough to break the relation. The pre-registered risk list materialised: all four
core tickers belong to one Iberian regulatory regime, which saw IFM's partial tender offer for Naturgy (2021), the
Iberian gas-price cap (2022-2023) and the Spanish temporary energy levy (2023-2024).

**Why it failed - FTT decay.** From 2021-01-16 the Spanish FTT taxes both legs of ENG.MC/RED.MC (≈ 20 EUR per 10 000
EUR round trip) and the Spanish leg of EDP.LS/NTGY.MC (≈ 10 EUR) - 7-14 % of the DEV net of 147.73 EUR per trade. The tax sets the sign but not the verdict: refunding it on all
seven trades (≤ ≈ 140 EUR) would leave the book flat (Sharpe ≈ 0), far from the 1.09 hurdle.

**Verdict.** *Falsified, not merely underpowered:* the point estimate is negative. By pre-registration the EUR-only
daily hypothesis is closed; the holdout is consumed for all 25 names and locked in code.

#### 4.1.4 Interpretation

Cointegration among regulated utilities is a property of a *regulatory phase*, not of the firms. Annual Engle-Granger
selection on expanding windows cannot distinguish a stable relation from a phase that is about to end, and the low
trade frequency of daily pairs (1-3 round trips per pair-year) means that breaks arrive before the evidence does.
Transaction taxes remove the thin residual margin. Both out-of-sample tests of the method - the US sleeve and the EUR
holdout - agree.

### 4.2 Frontier 2 - Fundamental Power Lead-Lag: Auction Efficiency & Intraday Impulse Decay

**Hypothesis H2a (daily lead-lag).** The day-ahead auction price, published at 13:00, leads utility returns at T+1 …
T+3. **Hypothesis H2b (intraday impulse).** An extreme auction outcome triggers a directional drift in the core
generators between 13:00 and the 17:30 close (or the next open).

**Signals.** With $B(D)$ the baseload (mean of all hours) of a complete CET/CEST delivery day and $T^{+}$ the next
trading day:

$$
x_T = \frac{B(T^{+})}{\overline{B}_{20}(T^{+})} - 1 \quad \text{(daily; MA over the 20 trading days before } T^{+}\text{)}, \qquad
x^{\text{ID}}_T = \frac{B(T+1)}{\overline{B}_{10}} - 1 \quad \text{(intraday; MA10)} .
$$

All inputs are published before T 13:00; the MA excludes the target day; MA ≥ 5 EUR/MWh.

#### 4.2.1 Daily lead-lag and event study

Design: per ticker × signal × return type (raw / relative to the leave-region-out sleeve) × lag −1 … +3 Pearson and
Spearman correlations with Newey-West t, BH per family of 125; pooled per firm type with Driscoll-Kraay errors. Event
study on $|x_T| \ge 30\,\%$ (sensitivity 20 % / 50 %), declustered per zone (≥ 7 grid days), market model, CAR windows
$[-1,+5]$, $[0,0]$ and the tradeable drift $[+1,+5]$. Sample: 3 242 grid days, **2 565 signal days**, **1 381** zone
events (704 spikes, 677 drops), 3 062 ticker-events.

**Table 4.4 - Pooled correlation of $x_T$ with returns (Driscoll-Kraay t in parentheses)**

| Returns | Group | Lag −1 (placebo) | Lag 0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|
| raw | generators (17) | −0.012 (−1.04) | −0.018 (−1.51) | −0.004 (−0.34) | +0.010 (0.86) | −0.003 (−0.32) |
| raw | networks (7) | −0.019 (−1.45) | **−0.036 (−2.50)** | −0.015 (−1.15) | −0.009 (−0.66) | −0.014 (−1.11) |
| raw | all (25) | −0.015 (−1.32) | −0.022 (−1.87) | −0.007 (−0.60) | +0.003 (0.25) | −0.008 (−0.75) |
| relative | all (25) | **−0.012 (−2.34)** | **−0.015 (−2.68)** | −0.004 (−0.87) | −0.007 (−1.37) | −0.010 (−1.90) |

**Table 4.5 - Event study, CAR$[-1,+5]$ (market model vs. leave-region-out benchmark)**

| | Generators | Networks | All |
|---|---|---|---|
| Spike > +30 % | +0.27 % (t 1.72) | −0.29 % (t −1.59) | +0.19 % (t 1.42) |
| Drop < −30 % | −0.14 % (t −0.69) | +0.04 % (t 0.14) | −0.11 % (t −0.57) |
| Spike: day 0 / drift $[+1,+5]$ | −0.00 % / +0.14 % | −0.07 % / −0.17 % | −0.01 % / +0.12 % |

Findings: **0 of 500** per-ticker correlation tests and **0 of 40** group event tests survive BH (smallest adjusted p
0.21 and 0.29). No lag 1-3 survives correction; apart from a single nominal value (networks, relative returns, lag 2,
−0.025, t −2.27 - 1 of 240 pooled tests) the nominal effects sit at lag 0 and are *negative* - and the pre-publication
placebo (lag −1) is as large, i.e. a common factor that is present before the auction, not a reaction to it. The day-0
reaction to extreme auctions is nil ($|\text{CAAR}| \le 0.07\,\%$). 2015-2019 shows nothing; 2020-2026 shows a
negative co-movement at lags −1, 0, 2, 3 with an equally strong placebo - a crisis regime (windfall levies, price caps,
rates), not lead-lag.

#### 4.2.2 Intraday post-auction impulse (8 core generators, 1h bars)

Design: spike $x^{\text{ID}}_T > +20\,\%$ → long, drop $< -20\,\%$ → short. Entry E1 = open of the first 1h bar at or
after 13:00 (VER.VI 13:55), E2 = close of that bar (latency variant); exit A = official 17:30 closing auction, exit B =
official open T+1. Sample: 3 165 ticker signal days, **1 503 events** (795 spikes, 708 drops) on 387 signal days.

**Table 4.6 - Pre-registered verdicts (signed, bps per trade)**

| Variant | Gross, pooled | Net at 35 bps + commission | Spikes | Drops | Sub-periods (hourly / 15-min MTU) | Verdict |
|---|---|---|---|---|---|---|
| E1 → A | **−1.4** (t −0.01) | −46.4 (t −14.5) | +4.0 | −7.5 | −3.3 / +0.4 | FAIL |
| E2 → A | +0.5 (t 0.77) | −44.5 (t −15.2) | +6.3 | −6.0 | −2.9 / +4.0 | FAIL |
| E1 → B | −3.7 (t −0.91) | −61.0 (t −15.5) | +6.1 | −14.8 | −7.5 / +0.1 | FAIL |
| E2 → B | −1.8 (t −0.37) | −59.0 (t −16.5) | +8.4 | −13.3 | −7.1 / +3.6 | FAIL |

The impulse does not decay - it never starts. The signed path from E1 to 14:00 / 15:00 / 16:00 / 17:30 is −1.8 / −2.0
/ −0.7 / −1.4 bps; the publication hour 12:00 → 13:00 is −1.9 bps (t −1.47), so the 13:00 entry misses no reaction;
the morning placebo 09:00 → 12:00 is −8.9 bps (t −1.17). The 95 % confidence interval of the primary cell is
**[−6.1, +6.1] bps** against a 45 bps round trip: even without any spread (commission and FTT only) the net is −11.4
bps (t −3.2). 0 of 14 per-ticker tests are BH-significant; the two nominal hits (IBE.MC, ELE.MC drops, −13.9 / −14.9
bps) have the wrong sign. Informational strategy view: Sharpe −10.2, PSR = DSR (N = 6) = 0.000.

#### 4.2.3 Interpretation: auction efficiency

The auction is not news for the equity. Our reading - consistent with the placebo and publication-hour results, but
not separately measured - is that its outcome is largely forecastable before 12:00 from forward curves, weather and gas
prices, so a ±20 % deviation from a trailing mean is not a surprise relative to market expectation; and one
delivery day is ≈ 1/365 of an integrated generator's annual volume, most of which is sold forward (§5.1). The daily
study (day-0 reaction ≤ 0.07 %) and the intraday study (95 % CI ±6 bps) are two resolutions of the same null result.

### 4.3 Frontier 3 - Clean Spark / Dark Spread & Commodity Futures: Spot Untradeability and Cointegration Failure

**Margins.** With power $P$ (EUR/MWh_el), gas $G$ (EUR/MWh_th), coal $C$ (EUR/t, API2 6 000 kcal/kg NAR =
6.978 MWh_th/t) and carbon $E$ (EUR/t):

$$
\text{CSS} = P - \frac{G}{0.50} - 0.375\,E, \qquad
\text{CDS} = P - \frac{C/6.978}{0.38} - 0.85\,E .
$$

Fuel and carbon enter at the settlement of the last trading day *before* the auction day (known from 18:00, strictly
before the 12:00 gate closure), checked row by row. Plausibility against known market structure: IT_NORD CSS is
positive in every year (gas sets the price there); DE CSS at $\eta = 0.50$ is mostly negative; DE CDS reaches +62.5
EUR/MWh in 2022 (the coal windfall of the gas crisis); ES CSS is strongly negative 2022-2025 because the Iberian
gas-price cap lowered the power price while TTF stayed high - not a margin that gas plants actually earned.

**Hypothesis H3a (margin lead-lag).** Margin shocks $z^{M}_{20} = (M(T^{+}) - \overline{M}_{20}) / SD_{20}$ lead the
returns of the registered margin earners (CSS: RWE, ENGI, ENEL, IBE, NTGY, ELE; CDS: RWE, FORTUM, EVN; renewable
capture: VER, EDPR, ERG, SLR; control: the 7 regulated grids).

**Hypothesis H3b (futures spread reversion).** The spark, dark and TTF↔EUA spreads mean-revert and can be traded
through futures - with no FTT.

#### 4.3.1 Margin lead-lag (1 060 tests)

**0 of 400** link correlation tests, **0 of 50** group event tests and **0 of 120** link event tests survive BH
(smallest adjusted p 0.09 and 0.146). Pooled correlations with raw returns at T+1 / T+2 / T+3: gas generators +0.006 /
+0.013 / −0.009, coal −0.010 / −0.005 / −0.009, renewables +0.009 / +0.016 / −0.000, control grids −0.010 / −0.009 /
−0.017 - all $|t| < 1.4$, $R^2 < 0.03\,\%$. The only nominal pooled hit belongs to the *control group* (grids, relative,
lag 2, t −2.56). The largest event value - renewables after a margin collapse, $[+1,+5]$ −0.64 % (t −3.00,
$p_{\text{BH}}$ 0.15) - flips sign at the 95/5 threshold (+0.17 %) and has no mirror image after expansions.

#### 4.3.2 Futures spread engine

Design (`futures-v1-2026-09-27`): nine variants (CSS, CDS, TTF↔EUA × rolling windows $W \in \{20, 60, 120\}$); entry
$2.0 \le |z| < 3.8$, reversal $|z| \le 0.5$, hard stop 3.8, time stop $\text{clip}(\lceil 2.5\, t_{1/2} \rceil, 5, 120)$;
fill at the next settlement; 1 m EUR gross notional; 60/40 chronological split with a 121-day embargo; $W^{*}$ chosen
on TRAIN; TTF↔EUA as $s = \ln G - \beta \ln E$ with $\beta$ from the TRAIN log-OLS. The power leg is a proxy - the
DE-LU day-ahead baseload - flagged `tradeable = False` *before* the run, because no power futures series exists in the
repository.

**Table 4.7 - Pre-registered verdicts per family**

| Family | $W^{*}$ | All legs tradeable | Premise | TEST Sharpe | TEST DSR (N = 14) | TEST net @ 10 bps | Verdict |
|---|---|---|---|---|---|---|---|
| CSS | 120 | ❌ | ✅ | 1.73 | 55.6 % | +5.26 m EUR | **FAIL** (tradeable, DSR) |
| CDS | 120 | ❌ | ✅ | 1.56 | 43.7 % | +3.21 m EUR | **FAIL** (tradeable, DSR) |
| TTF ↔ EUA | 20 | ✅ | ❌ (EG p 0.33) | **−0.19** | 0.1 % | −108 290 EUR | **FAIL** (premise, Sharpe, DSR, stress, ex-crisis) |

**Table 4.8 - Leg decomposition of gross P&L (FULL sample, EUR)**

| Variant | Gross | TTF | EUA | Coal | Power (spot proxy) | Tradeable legs |
|---|---|---|---|---|---|---|
| css_W20 | +15 402 156 | −71 640 | +54 823 | - | **+15 418 973** | −16 817 |
| css_W120 | +14 672 746 | +292 013 | +59 717 | - | **+14 321 016** | +351 730 |
| cds_W20 | +15 681 889 | - | +133 842 | +25 550 | **+15 522 498** | +159 391 |
| cds_W120 | +15 594 228 | - | +76 466 | −58 569 | **+15 576 331** | +17 897 |
| ttf_eua_W20 | −706 836 | −131 125 | −575 711 | - | - | −706 836 |

**The spot-untradeability illusion.** CSS and CDS show FULL Sharpe ratios of 1.49-1.79, hit rates of 71-82 % and
break-even spreads above 1 000 bps per leg - and **98-103 % of every variant's gross P&L comes from the power leg**.
The tradeable legs of the same trades reach net Sharpe −0.44 … +0.33. The mechanism is structural: day-ahead power is
non-storable, and the price $P_d$ belongs to one delivery day $d$. The "position" of the proxy earns
$P_{d+1} - P_d$, a difference between two *different products*; no instrument pays $P_d$ at $d+1$. Weekly patterns and
weather make these differences mean-revert mechanically (ACF of daily changes at lags 1/2: power −0.13 / −0.19, CSS
−0.17 / −0.24; TRAIN half-lives 2.4 days for CSS and 6.6 days for CDS). A month future
$F^{(M)}_t \approx \mathbb{E}_t\bigl[\tfrac{1}{\lvert M \rvert}\sum_{d \in M} P_d\bigr]$ averages over its delivery
period and does not inherit this reversion. The CSS/CDS numbers are the returns of a trade that does not exist - not an
upper bound for a real futures spark spread. Without the pre-registered tradeability flag, this variant would have
been the most attractive result of the entire programme.

**The cointegration failure.** TTF↔EUA, the only fully tradeable spread, misses its premise on TRAIN ($\beta$ = 1.158,
Engle-Granger p = 0.33, half-life 118 days). It loses in every window - FULL Sharpe −0.29 / −0.36 / −0.31, TRAIN −0.35
/ −0.48 / −0.38, TEST ($W^{*}$ = 20) −0.19 with −85 923 EUR on 28 trades - and is negative already at zero cost (FULL
−0.71 … −1.14 m EUR), with drawdowns of −1.03 … −1.56 m EUR on 1 m EUR gross after TTF broke away from EUA in
2021/22. A 3.8σ stop on a rolling z does not protect against a regime change.

**Verdict.** H3a falsified at daily frequency; H3b falsified for TTF↔EUA; the futures CSS/CDS question is **not
testable** with the repository's data (it needs EEX Phelix-DE settlements and per-contract TTF prices, both paid
data).

### 4.4 Frontier 4 - Renewable Imbalances & Grid Shock: Real-Time Pre-emption vs. ENTSO-E Publication Delay

**Hypothesis H4.** Large realised forecast errors of wind and solar generation predict equity returns: under-supply
favours conventional generators (group A, long RWE.DE / VER.VI / ENGI.PA), over-supply hurts merchant renewables
(group B, short EDPR.LS / SLR.MC / ERG.MI).

**Signal.** For window $w$ (`pre` 08:00-12:00, `post` 12:00-16:00 CET/CEST), day $d$, generation type $k$, actual
$A_h$ and day-ahead forecast $F^{\text{DA}}_h$:

$$
\Delta_{w,k}(d) = \frac{1}{\lvert w \rvert} \sum_{h \in w} \bigl(A_{h,k} - F^{\text{DA}}_{h,k}\bigr), \qquad
z_{w,k}(d) = \frac{\Delta_{w,k}(d) - \operatorname{mean}_{60}}{\operatorname{sd}_{60}},
$$

with mean and standard deviation over the valid windows of the 60 calendar days before $d$ (≥ 40). Shock A: $z \le -2$;
shock B: $z \ge +2$. The window deviation is known at window end + 1 h (13:00 and 17:00). Cells: 1h 13:00 → 17:30
(primary) and latency variant; EOD close → close T+1 / T+2 (primary) and open-based latency variants; day-0 diagnostics
(not tradeable). Sample: EOD 2018-02-10 → 2026-09-25 (73-268 trades per hypothesis), 1h 2024-09-30 → 2026-09-25 (32-51
trades); 110-150 shock-A and 53-100 shock-B days per zone × type × window.

**Results.** **0 of 25** pre-registered verdicts pass; **0 of 136** tests of the BH family on raw returns (smallest
$p_{\text{BH}}$ 0.372) and 0 of 136 on excess returns (0.464) are significant.

- *EOD T+1 / T+2:* gross −17 … +55 bps in all 20 cells, net negative in 19 of 20 (exception A/offshore
  `pre|C0→C2` +10.0 bps, t 0.35). A/wind onshore flips sign between 2018-2021 (+29 … +69 bps) and 2022-2026 (−7 … −33).
  The largest candidate, A/offshore (+17 … +55 bps), is **not direction-specific**: the same long position also earns
  after offshore *over*-supply (opposite shock `post|C0→C2` +46.7 bps, t 2.35) - drift of RWE/VER, not forecast-error
  information. Group B has the wrong sign in 6 of 8 EOD cells.
- *1h 13:00 → 17:30:* B/wind onshore +55.9 bps (t 2.70, $p_{\text{BH}}$ 0.372) on 32 trades, net +10.9 (t 0.53); it
  halves at ±1.5σ (+25.1, t 1.55) and the opposite shock earns similarly (B/solar +42.4, t 1.67) - the afternoon
  down-drift of renewables in 2024-2026, not a shock signal.
- *Strategy view (informational):* all 10 baskets net Sharpe −2.25 … −0.23; DSR (N = 30) ≤ 0.9 %.

**Table 4.9 - Day-0 reaction (not tradeable): the information is priced before it is published**

| Group / type | Open → 12:00 (during the morning window) | Close T−1 → close T, afternoon shock | Next-day follow-through (post-window, close T → close T+1) |
|---|---|---|---|
| A / solar | +9.4 bps (t 0.56) | **+31.5 bps (t 2.37)** | +7.8 bps (n.s.) |
| A / wind onshore | −5.4 bps (t −0.21) | **+27.3 bps (t 2.01)** | +13.2 bps (n.s.) |
| A / wind offshore | **+39.4 bps (t 2.50)** | +23.3 bps (t 1.46) | +30.1 bps (t 1.66, net −14.9) |

**Interpretation: real-time pre-emption.** The only systematic reaction is *contemporaneous*: conventional generators
move while the forecast error is occurring, before ENTSO-E has published the actual generation, and nothing carries
into T+1 or T+2. ENTSO-E's transparency data are the *last* public record of an imbalance: TSOs observe infeed in real
time through their SCADA telemetry and publish live infeed dashboards, the continuous intraday market (SIDC) and
balancing prices re-price within minutes, and the regulation allows actual generation to be published up to one hour
after the market time unit. By the time a strategy can act on the ENTSO-E record (13:00 or 17:00, or the next close)
the information is in the price. This mechanism is an *inference* consistent with the day-0 pattern; real-time TSO or
intraday data were not part of the study (§6.4).

**Falsified or not proven.** For 13 of the 25 verdicts the upper 95 % confidence bound lies below the 45 bps + FTT
hurdle (A/solar and A/wind onshore completely): *falsified*. A/offshore and B/solar (17-61 signal dates, wide
intervals) and two B/wind cells are *not proven* - their bounds reach 48-100 bps, but they show no direction-specific
evidence. **Consequence for veto layer 2:** realised wind/solar forecast errors do not predict next-day utility
returns; a weather veto built on them would remove trades at random.

### 4.5 Frontier 5 - Non-Linear Machine-Learning Feature Store

**Hypothesis H5.** A non-linear model on a point-in-time panel of fundamental features (weather, power and spreads,
cross-zone dislocation, grid stress, commodities) predicts the next-day sector-relative return of the 25 names beyond
what equity controls explain, and does so tradeably.

**Target and clock.** Decision at T 17:15 CET/CEST, entry at the close of T, exit at the close of the next grid day:

$$
y_{i,T} = r_{i,\,T \to T+1} - r_{\text{EXH9},\,T \to T+1}, \qquad \ell_{i,T} = \mathbb{1}\{y_{i,T} > 0\} .
$$

**Table 4.10 - Feature registry (37 features; FUND = 27, CTRL = 11, `exposure` in both)**

| Family | n | Examples | Construction |
|---|---|---|---|
| Weather | 3 | `temp_anom_1d`, `temp_anom_5d`, `hdd_anom_5d` | zone temperature − rolling 5-year climatology (same calendar window ± 7 days, previous years only) |
| Power & spreads | 12 | `pw_zdow`, `css_zdow`, `cds_zdow`, `css_margin_share`, `css_cds_ratio`, `css_gk_rel20`, `css_rv_rel20`, `xz_diff_z60`, `g_de_fr_z60`, `g_es_pt_rel` | same-weekday z (8 weeks, sd floor); bounded gas-vs-coal ratio $(\text{CSS}-\text{CDS})/(\lvert\text{CSS}\rvert+\lvert\text{CDS}\rvert+1)$; level-form Garman-Klass volatility of the hourly spread profile; cross-zone z with sd floor |
| Grid stress | 4 | `imb_z_pre`, `imb_z_post`, `grid_stress_keur_h`, `grid_stress_x` | causal 60-day z of the window forecast error (§4.4); shortfall × gas marginal cost (TTF/0.50 + 0.375·EUA of T−1) in kEUR/h; −z_post × relative gas level |
| Commodities | 7 | `ttf_ret5`, `ttf_ret20`, `ttf_z250`, `ttf_rv20`, `eua_ret5`, `eua_ret20`, `coal_ret20` | roll-neutralised futures log returns, realised volatility, 250-day level z |
| Static | 1 | `exposure` | registered exposure category |
| Equity controls | 10 | `sec_ret5`, `mkt_ret5`, `eq_gk_vol20`, `eq_ret1_x`, `eq_ret5_x`, `eq_ret20_x`, `eq_gap_x`, `eq_vol_ratio`, … | stock − sector returns T−1 / 5 / 20, overnight gap, GK volatility, sector and market trends (blind to the close of T) |

No calendar features by design. Every family enters a row only if its source is strictly earlier than the decision
and within its staleness limit; the perturbation check of §2.4 ran on this panel.

**Models (fixed a priori, no tuning, no early stopping).** LightGBM regressor (L2 on the training fold's 1 %/99 %
winsorised target) and classifier - 400 trees, learning rate 0.02, 15 leaves, depth 4, ≥ 300 rows per leaf, 70 %
row/column bagging, $\lambda = 10$ - and a ridge baseline ($\alpha = 10$), each on FUND, CTRL and ALL.

**Evaluation.** The daily cross-sectional information coefficient over ≥ 8 names,
$\text{IC}_t = \rho^{\text{Spearman}}\bigl(\hat y_{\cdot,t},\, y_{\cdot,t}\bigr)$, averaged over HOLD days with
$\widehat{SE} = \max(\widehat{SE}_{\text{NW}(5)}, \widehat{SE}_{\text{iid}})$; pooled AUC and log-loss skill;
rotation null (200 refits); SHAP (TreeSHAP, SHAP interaction values) against 50 null importances with max-statistic
FWER; 8 pre-registered regimes plus the SHAP-discovered top interaction (R9), thresholds from DEV quantiles only.
**Modul A PASS ⇔ V1 ∧ V2 ∧ V4.**

**Table 4.11 - HOLD walk-forward (binding, 862 days, 21 470 ticker-days)**

| Model · set | Mean IC | t | $p_{\text{perm}}$ | IC halves | AUC | Log-loss skill |
|---|---|---|---|---|---|---|
| LightGBM reg · **FUND** | **+0.0022** | 0.24 | 0.219 | −0.0149 / +0.0192 | - | - |
| LightGBM reg · CTRL | +0.0105 | 1.31 | - | −0.0023 / +0.0234 | - | - |
| LightGBM reg · ALL | +0.0137 | 1.63 | 0.025 | −0.0000 / +0.0273 | - | - |
| LightGBM clf · **FUND** | +0.0117 | 1.37 | 0.075 | +0.0098 / +0.0135 | **0.5054** ($p_{\text{perm}}$ 0.095) | **−0.19 %** |
| LightGBM clf · ALL | +0.0151 | 1.83 | 0.030 | +0.0032 / +0.0271 | 0.5077 ($p_{\text{perm}}$ 0.040) | −0.14 % |
| Ridge · FUND | −0.0066 | −0.76 | - | −0.0131 / −0.0001 | - | - |
| **ALL − CTRL** (paired) | **+0.0031** | 0.31 | - | - | - | - |
| LightGBM − ridge (ALL) | +0.0127 | 1.24 | - | - | - | - |

**Table 4.12 - Pre-registered verdicts**

| Verdict | Criterion | Result |
|---|---|---|
| V1 fundamental information | FUND regressor IC > 0, t ≥ 1.96, $p_{\text{perm}}$ < 5 %, both halves > 0 | ❌ (t 0.24, $p_{\text{perm}}$ 0.22, first half negative) |
| V2 increment over controls | ALL − CTRL > 0 with t ≥ 1.96 | ❌ (+0.0031, t 0.31) |
| V3 non-linearity | LightGBM − ridge (ALL) > 0 with t ≥ 1.96 | ❌ (+0.0127, t 1.24) |
| V4 tradeable after costs | long top-3 / short bottom-3 daily, net > 0 and DSR (N = 11) ≥ 95 % | ❌ (net −69.9 bps/day, DSR 0) |
| V5 classifier | FUND AUC > 0.5 with $p_{\text{perm}}$ < 5 % | ❌ (0.5054, $p_{\text{perm}}$ 0.095) |
| V6 regime alpha | a regime cell with $p_{\text{BH}}$ < 5 %, t ≥ 1.96, net > 0, both halves > 0 | ❌ (0 of 27; smallest $p_{\text{BH}}$ 0.804) |
| **Modul A** | V1 ∧ V2 ∧ V4 | **❌ FAIL** |

**SHAP against the null.** 0 of 37 features and 0 of 666 interaction pairs are informative (smallest FWER p 0.216,
`sec_ret5`). The largest contributions are the sector and market trend (`sec_ret5`, `mkt_ret5`), the stock's own
Garman-Klass volatility and one carbon return (`eua_ret20`, marginal p 0.020, FWER 0.49). Three marginal hits among 37
features match the ≈ 1.9 expected under the null; the strongest interaction is control × control
(`eq_gk_vol20` × `sec_ret5`); fold-to-fold rank stability is only 0.48. The DEV-discovered regime R9
(`temp_anom_5d` high × `eua_ret20` low) shows nothing on HOLD.

**Regimes.** The textbook regime "high spread volatility and cold" (R1) yields +2.2 bps for integrated generators
(t 1.35) against ≈ 60 bps + FTT per hedged trade. The largest point estimates (R4 grid stress / R7 zone dislocation,
renewables, +41.9 / +38.9 bps) rest on 74 HOLD rows each, t ≤ 1.61, inconsistent halves, and are net negative.

**Economics.** The ALL-regressor long/short book earns +1.56 bps per day gross at a daily turnover of 2.64 and loses
−69.9 bps per day net (Sharpe −9.3); its break-even round-trip cost is **−8 bps**. A rough linear extrapolation
requires an IC of ≈ 0.6 - about 45 times the measured ALL IC - to cover ≈ 71 bps of daily turnover cost plus FTT.
Daily re-ranking at a 45 bps round trip is uneconomic for any model.

**Falsified, not underpowered.** The 95 % confidence interval of the FUND IC, ≈ [−0.016, +0.020], excludes any
fundamental IC above 0.020, while the pre-freeze power check detected an IC of 0.05 in 5 of 5 seeds. Smaller ICs are
not excluded - but by the economics above they are irrelevant. The feature store remains as audited infrastructure
for longer-horizon hypotheses (§6).

### 4.6 Cross-frontier synthesis

**Table 4.13 - Largest measured effect versus cost hurdle**

| Frontier | Largest effect in trade direction (tradeable interval) | Statistical status | Hurdle | Effect / hurdle |
|---|---|---|---|---|
| F1 | holdout: −17.89 EUR per trade (−0.18 % of 10 000 EUR gross) | Sharpe −0.06, DSR 9.0 % | 60-80 bps + FTT | < 0 |
| F2 daily | within-zone contrast generators − networks after spikes, drift $[+1,+5]$ +0.37 % | p 0.107 (nominal), 0/40 BH | 60-80 bps (pair) | ≈ 0.5 |
| F2 intraday | primary E1 → A −1.4 bps; best sub-cell (15-min era spikes, E2 → T+1 open) +20.5 bps | primary CI ±6 bps; sub-cell t 2.03, 2 of 300 cells, drops wrong-signed | 45 bps (+FTT overnight) | < 0 / ≈ 0.45 |
| F3 margins | renewables post-collapse −0.64 % over 5 days (short) | $p_{\text{BH}}$ 0.15; sign flips | 60-80 bps + FTT | ≈ 0.9, not robust |
| F3 futures | tradeable legs: net Sharpe ≤ +0.33 (post hoc); TTF↔EUA < 0 | EG p 0.33 | 2 bps/leg | < 0 / n.a. |
| F4 | 1h B/wind onshore +55.9 bps, 32 trades | $p_{\text{BH}}$ 0.37; not direction-specific | 45 bps (+FTT overnight) | 1.2 gross, not robust |
| F5 | FUND IC +0.0022; ALL gross +1.56 bps/day | t 0.24 / n.s. | ≈ 71 bps/day turnover | ≈ 0.02 |

**Table 4.14 - Multiple-testing ledger**

| Study | Documented tests | Corrected families | Discoveries |
|---|---|---|---|
| F1 registered trials | 5 DSR trials (trial log N = 5) | DSR with growing $N$ | 0 |
| F2 power lead-lag | 1 076 | BH per family (500 correlation, 40 event) | 0 |
| F2 intraday impulse | 300 | BH per ticker × sign (14) | 0 |
| F3 margin lead-lag | 1 060 | BH (400 correlation, 50 group + 120 link events) | 0 |
| F3 futures spreads | 27 variant × window evaluations (+ 6 cost levels) | DSR at N = 14 | 0 |
| F4 renewable imbalance | 477 | BH over 136 + 136 | 0 |
| F5 ML feature store | 761 (9 HOLD cells, 4 paired comparisons, 18 DEV cells, 37 + 666 SHAP, 27 regimes) + 250 null refits | rotation null, max-stat FWER, BH over 27 | 0 |
| **Total** | **3 701 exploratory tests + 5 registered trials** | | **0** |

All exploratory tests count as prior exploration for any future registration on the same material. The next
registered trial is $N = 6$.

**Table 4.15 - Classification of every hypothesis**

| Class | Hypotheses |
|---|---|
| **Falsified** | F1 daily pairs (holdout Sharpe < 0; US sleeve first look < 0); F2 daily lead-lag (0/540 BH, placebo = event lag); F2 intraday impulse (95 % CI ±6 bps vs. 45 bps); F3 margin lead-lag (0/570 BH); F3 TTF↔EUA (negative before costs); F4 A/solar, A/wind onshore, three B/wind EOD cells (13 of 25 upper bounds below the hurdle); F5 fundamental IC > 0.02; F5 V4 (break-even cost < 0) |
| **Not proven** | F1 hourly trials #3/#4 (OOS Sharpe +0.74 / +0.11 on 12 / 10 trades, DSR 45.3 % / 17.1 %; design invalidated post hoc by the β-mismatch and the mean-drift trap, superseded by the daily path); F4 A/offshore and B/solar cells, two B/wind cells (wide intervals, no direction-specific evidence); F5 ICs < 0.02 (not excluded, economically irrelevant) |
| **Rejected - design contaminated** | F1 hourly trials #1/#2 (unaligned bar grid; #2 OOS Sharpe −0.70, DSR 4.6 %, half-life unit error) |
| **Not testable with available data** | F3 futures CSS/CDS (no EEX Phelix-DE settlements, no per-contract TTF); intraday strategies on the 2022 crisis (Yahoo 1h history ≈ 730 days) |
| **Pass** | none |

---

## 5. Microstructure & Economic Implications: Why This Market Is Efficient

The five frontiers fail for different proximate reasons, but the reasons share one structure: the information the
strategies condition on is either *already hedged away* at the firm level, *already priced* before it becomes public
data, or *too small* to clear the friction band. We call this a **friction-bounded equilibrium**: a predictable
component $\mu_\tau = \mathbb{E}[r \mid \mathcal{F}_\tau]$ can persist without being arbitraged only while

$$
\lvert \mu_\tau \rvert \;\le\; c^{\text{rt}}_\tau = \text{spread} + \text{commission} + \text{FTT} + \text{borrow} + \text{impact},
$$

and every measured $\mu$ in this programme either lies inside that band or is statistically indistinguishable from
zero (Table 4.13): the only two cells whose gross point estimate clears the hurdle (F4: 1h B/wind onshore +55.9 bps,
EOD A/offshore +55.0 bps) are net +10.9 / +10.0 bps with t 0.53 / 0.35 and are not direction-specific.

### 5.1 Corporate hedging dampens spot exposure

Integrated generators sell most of their output forward, one to three years ahead, and add contracts-for-difference
and long-term PPAs. Issuer disclosures give orders of magnitude *(external evidence, not measured in this repository)*:

| Issuer | Disclosure | Hedge ratio (hedged price) |
|---|---|---|
| ENGIE | FY 2025 databook, France nuclear & hydro outright generation, as of 2025-12-31 | 2026: **100 %** (81 EUR/MWh) · 2027: 66 % (62) · 2028: 42 % (62) |
| Fortum | Q1 2026 interim report, Nordic generation | rest of 2026: **≈ 75 %** (39 EUR/MWh) · 2027: ≈ 60 % (40) |
| RWE | H1 2026 interim report | generation prices hedged on forward markets "up to three years in advance", plus CfDs and long-term fixed-price agreements |

The stylised picture is a front-year hedge ratio $h$ of roughly 70-100 %, falling to 40-65 % two to three years out.
For a baseload generator with annual volume $Q$, a price shock $\Delta P_d$ on one delivery day moves annual gross
margin by approximately

$$
\Delta\Pi \;\approx\; (1 - h)\,\frac{Q}{365}\,\Delta P_d, \qquad
\frac{\Delta\Pi}{\overline{P}\,Q} \approx (1-h)\,\frac{1}{365}\,\frac{\Delta P_d}{\overline{P}} .
$$

With $h = 0.8$ and a +30 % day-ahead spike, the effect is ≈ 0.2 × 0.0027 × 0.30 ≈ **0.016 %** of annual generation
revenue - invisible against a daily sector-relative return volatility of ≈ 130 bps (SD of the ML target: 132.4 bps). This is
exactly what F2 measures (day-0 reaction ≤ 0.07 %) and what F3 measures for margins. Equity value loads on the forward
curve, on regulation and on the capital cycle - not on the daily spot print. The exception proves the rule: merchant
renewables, which hedge less, show the only (non-robust) day-0 reaction to DA spikes (+0.48 %, t 2.75, not
BH-significant).

### 5.2 Information pre-emption: public data arrive last

Every fundamental series used here is a *public, scheduled* record, and each is pre-empted by a faster channel:

| Public record (our signal) | Faster channel that pre-empts it | Evidence in this programme |
|---|---|---|
| SDAC day-ahead price, published ≈ 12:42-13:00 | forward curves, weather and gas forecasts before the gate closure | F2: placebo lag −1 as large as lag 0; publication hour 12:00 → 13:00 −1.9 bps; no drift after 13:00 |
| ENTSO-E actual generation (≤ 1 h after the MTU) and DA forecast (D−1 18:00) | TSO SCADA telemetry and live infeed dashboards, continuous intraday (SIDC) trading, balancing prices | F4: day-0 reactions +27 … +39 bps while the error occurs; no T+1/T+2 follow-through |
| Fuel and carbon settlements (18:00) | continuous futures trading during the session | F3: margin shocks carry no lead over equities (0/570 BH) |
| Realised weather (ERA5) | NWP forecasts consumed by power traders days ahead | F5: weather anomalies uninformative (0/3 features, R1/R9 regimes null) |

Real-time pre-emption is inferred from the timing pattern; the faster channels themselves were not in the data (§6).

### 5.3 Transaction taxes as structural barriers

FTTs are designed to tax exactly the activity a relative-value book consists of:

- **They tax purchases** - the long leg at entry *and* the short leg at the cover. A pair on two taxed names pays twice
  per round trip: ≈ 20 EUR per 10 000 EUR gross on ENG.MC/RED.MC (ES 0.2 % on both legs), ≈ 10 EUR on an IT/IT pair
  (≈ 20 EUR from 2026), ≈ 21 EUR on ENGI.PA/ENEL.MI at $\beta$ = 0.8 (≈ 31 EUR from 2026). Against a DEV net of 147.73
  EUR per trade, the Spanish tax alone is 7-14 % (one or both legs Spanish); against the holdout's −17.89 EUR, it
  decides the sign.
- **They exempt intraday round trips** (net daily purchase), pushing activity to intraday horizons - where F2 and F4
  find no effect at all.
- **They rise over time**: FR 0.2 → 0.3 → 0.4 %, IT 0.1 → 0.2 % - a slow decay of any residual margin that a
  historical backtest without date-exact taxes would miss. The UK SDRT (0.5 %, ≈ 50 EUR per 10 000 EUR round trip,
  ≈ 1/3 of the EUR DEV net per trade) lifts the stage-6 target profit of a UK pair to ≈ 180-210 bps; the UK sleeve
  selected no pair at all (run 6).

In the stage-6 hurdle (3 × cost) an IT/IT pair needs 30 bps (after 2025-12-31: 60 bps) and a FR/FR pair 90 bps
(120 bps) more target profit than an untaxed pair. (In the development folds every IT/FR pair had already failed at
stages 1-4 - cointegration, BH, β band, β stability - before the tax hurdle could bind.)

### 5.4 Regime instability and regulatory risk

European utilities trade in regulatory regimes: price caps, windfall levies, capacity mechanisms, network-tariff
periods, state ownership and takeover interventions. The evidence:

- $\beta$ drift of 35-42 % over the regulatory phases 2014-2018 blocked the near-miss pairs under the ±30 % stability
  rule (diagnostics #7), and drift of 49-133 % between sub-windows blocked every remaining pair under ±45 %
  (diagnostics #10); the anchor pair of the DEV result did not survive one additional year of data.
- The Iberian gas-price cap (06/2022-12/2023) decoupled ES/PT power from TTF and produced deeply negative "margins"
  that no plant earned; TTF broke away from EUA in 2021/22 and never returned.
- The 2020-2026 period turned the (placebo-confirmed) co-movement of utilities with power prices negative - a crisis
  factor (levies, caps, rates), not information.

A rolling z-score treats a regime change as an extreme deviation and *enters* against it; neither the 3.8σ hard stop on a
rolling frame nor an annual refit protects a position that is open when the break arrives.

### 5.5 Microstructure measurement

Bar-based estimators disagree by an order of magnitude: EDGE on 1h bars gives 2.4-4.6 bps for the liquid generators
while the project reference is 30-40 bps; the last 1h bar misses the closing auction for six of the eight core names
(five of seven venues; median gap 11-15 bps, VER.VI 27 bps). The true quoted cost of a large-cap European utility is therefore uncertain - but **no
verdict depends on it**:

| Frontier | Result at the lowest defensible cost |
|---|---|
| F1 | refunding every FTT leaves the holdout at Sharpe ≈ 0 |
| F2 intraday | net −15.7 bps (t −4.6) at EDGE cost; −11.4 bps with zero spread |
| F3 TTF↔EUA | negative before any cost |
| F4 | best 1h cell at EDGE cost +31.0 bps (t 1.40) - still not significant, not direction-specific |
| F5 | break-even round-trip cost −8 bps (negative) |

Lower costs cannot rescue effects whose gross estimate is zero or statistically indistinguishable from zero.

### 5.6 Implications for the trading system

1. **Signal layer.** No pair-selection method tested produces a validated edge; the hourly live engine remains
   alert/paper-only, and the daily path gets no live port.
2. **Veto layer 1 (CSS).** Margins lead nothing (F3) and the day-ahead print leads nothing (F2). A CSS veto has no
   *predictive* justification; at most it could be a *regime* filter, which is a new trial.
3. **Veto layer 2 (weather).** Realised forecast errors (F4) and temperature anomalies (F5) are uninformative; a weather
   veto would remove trades at random.
4. **Execution guard.** The spread guard mainly removed trades (423 of 438 candidates in trial #4); its calibration
   should move from bar estimators to quotes.
5. **Capital allocation.** Under the risk-first mandate, the correct allocation to these strategy families is zero.

---

## 6. Conclusion & Future Directions for Tick-Level / REMIT Research

### 6.1 Conclusion

At the horizons tested - intraday (13:00 → close), one to five trading days, and pair/spread holding periods of days
to months - and with the data available (public, scheduled, bar-level), European
power and utility equities behave as a friction-bounded efficient market. Statistical relative value decays with
regulatory regimes before it can be harvested; power, margin, imbalance and weather fundamentals are either hedged
away at the firm level or priced before they are published; and non-linear combinations of 37 point-in-time features
add nothing to equity controls. Across 43 pre-registered verdicts and ≈ 3 700 exploratory tests nothing survives
multiplicity correction, and the only clean out-of-sample test returns a negative Sharpe ratio. The protocol - frozen
specifications, publication-time data, purged validation, DSR, date-exact taxes - did what it was built for: it
prevented four apparent edges, with Sharpe ratios of up to 15.23, from reaching capital.

### 6.2 What would change this conclusion

A future claim requires, at a minimum:

1. **A new pre-registration** (trial $N \ge 6$, specification committed before data contact), counting all prior
   exploration listed in Table 4.14.
2. **A forward test.** 2020-2026 is consumed for the 25 EUR names; historical intraday data on the same names and years
   are development material. The binding test must be forward paper trading from the registration date with a fixed
   length and a minimum trade count - or run on untouched instruments.
3. **Power by construction.** At $N = 6$ the out-of-sample Sharpe must exceed ≈ 1.5 over 1 000 days or ≈ 3.1 over 237
   days (Table 3.3); the design must deliver enough independent trades to reach that hurdle.
4. **Measured, not scheduled, timestamps** and **quote-based costs.**

### 6.3 Tick-level research agenda

| # | Direction | Why it is not already falsified | Data requirement |
|---|---|---|---|
| T1 | Quote-level cost calibration and closing-auction microstructure | the cost band itself is uncertain (EDGE 2-5 bps vs. 30-40 bps reference) | top-of-book quotes and auction imbalance feeds for the 25 names |
| T2 | Sub-minute event studies around measured publication times (SDAC results, TSO data, ENTSO-E) | F2/F4 used schedule-derived bounds; reactions within the publication window are unmeasured | feed-arrival timestamps, tick data for equities and power |
| T3 | Continuous intraday (SIDC) and balancing prices as the real-time counterpart of F4 | the day-0 pattern suggests information lives *inside* the session | SIDC trades/quotes, TSO imbalance prices, infeed telemetry |
| T4 | Genuine futures spark/dark spreads | F3 futures CSS/CDS is untested, not falsified | EEX Phelix-DE base month/quarter/cal settlements, per-contract TTF |
| T5 | Longer-horizon targets on the existing feature store | F5 failed on turnover cost at T+1 by construction | none beyond the store (weekly/monthly targets) |

### 6.4 REMIT inside-information research

The most promising untested channel is **firm-specific, unscheduled, legally mandated inside information**. REMIT
(Regulation (EU) No 1227/2011, amended by Regulation (EU) 2024/1106 - "REMIT II", in force since 7 May 2024) obliges
market participants to disclose inside information - notably the planned and *unplanned unavailability* of production,
storage and transmission facilities - promptly and publicly; REMIT II makes disclosure through inside information
platforms (IIPs) mandatory. Such urgent market messages (UMMs) differ from every signal tested here in three ways:
they are **unscheduled** (not forecastable from forwards or weather), **firm-specific** (a unit has one owner), and
**not neutralised by hedging** - an unplanned outage forces the owner to source already-sold volumes at replacement
cost, turning the hedge into a short position.

A pre-registrable design:

1. **Registry** of generation units (≥ a capacity threshold) → owner → listed equity, frozen before any return contact.
2. **Event time** = UMM publication timestamp on the IIP (to the second), with measured feed latency; event classes by
   unavailable capacity, duration and fuel type.
3. **Responses** on tick data: owner's return relative to the sector, competitors' returns (price channel), and the
   forward-power reaction as a benchmark for information speed.
4. **Tradeability**: drift measured from the *first executable quote after publication*, net of quoted spreads;
   intraday round trips are FTT-exempt.
5. **Validation**: purged event-time cross-validation, BH over event classes, DSR at $N \ge 6$, forward paper test.

If the European power-equity complex has an informational inefficiency left, it is most likely to be found here -
at the tick level, around unscheduled disclosures - and not in daily fundamentals.

> **Addendum 2026-09-30 - trial #6 (DOCUMENTATION.md §4o).** A first, bar-level version of this design was registered and
> run as trial N = 6: 361 unplanned outages (> 0.5 % of zonal load, TP stamps Nov 2025 → Sep 2026, 137 trading days),
> victim-short / beneficiary-long basket from the first full 1h bar after publication to the close. Result: −0.1 bps per
> event gross (day mean −4.8, t −1.33, 95 % CI [−11.9, +2.3]), −10.1 bps net, Sharpe −3.89, DSR 0.000 → **FAIL**. The TP
> history before 2025-11-11 carries batch re-stamps and only latest revisions, so steps 2-4 above (IIP timestamps, tick
> data, forward test on the live poller log) remain the open - and now the only - REMIT route.

> **Addendum 2026-09-30 - trial #7 (DOCUMENTATION.md §4p).** A gas-market alt-data hypothesis was registered and run as
> trial N = 7: ECMWF IFS HRES T+7 run-to-run temperature shift (NW-Europe, gas-weighted) beyond ±2 °C combined with EU4
> storage above / below its 5-year seasonal norm (AGSI+), TTF entered at the settlement of the signal day, ladder exits
> T+2 / T+3 / T+5. 77 events (2024-03 → 2026-09): +14.6 bps gross (t 0.19, 95 % CI [−136, +165]), shorts −246 bps
> (wrong sign), forecast shift without the storage filter −4.4 bps (t −0.11), excess over the storage-regime drift +22 bps
> (t 0.32); Sharpe 0.07, DSR 0.100 → **FAIL**. The storage filter chose the direction for whole years (STI > 0 only in
> 2024); deterministic day-7/8 run revisions are largely model-specific (ECMWF vs. GFS Δ correlation 0.07). Next trial:
> N = 8.

---

## 7. Threats to Validity and Limitations

1. **Publication times are regulatory bounds, not measurements** (SDAC 13:00, ENTSO-E actual ≤ 1 h, DA forecast D−1
   18:00). Real delays are covered only by latency variants (E2, O1).
2. **Data vintages.** Yahoo revisions moved the core pair RED.MC/ENG.MC across the BH threshold between two snapshots;
   ENTSO-E revises generation data silently (vintage pinned by raw caches); the 1h store cannot be re-downloaded
   (730-day window) and must be backed up.
3. **Survivorship and universe choice.** The EUR universe is today's constituents; the deactivated US sleeve was chosen
   by 2026 index weights (PG&E, with its 2018/19 fat-tail event, not included).
4. **Proxies.** EUA spot instead of the December future; spliced TTF/API2 front-month series with calendar-rule roll
   neutralisation; no EGSI; hard-coal CDS as a lignite proxy; ERA5 reanalysis instead of real-time vintages; primary
   price zone per ticker only (multi-zone exposures of Fortum, EDPR, ERG not weighted).
5. **Short intraday history.** Yahoo 1h covers ≈ 730 days (2024-2026); the 2022 crisis is outside every intraday test.
6. **Exploratory studies ran on consumed data** (2018-2026 lies in the consumed holdout of the EUR sleeve). This
   contaminates *positive* findings, not negative ones: re-use of seen data inflates false discoveries, and none
   occurred.
7. **Self-administered pre-registration.** Specifications were committed before first contact, but some commits were
   pushed later ("push pending"); git timestamps are self-reported. Independent timestamping (remote push or a public
   registry) would strengthen future registrations.
8. **Trial-log integrity.** The authoritative log (N = 5) lives on the research server; the repository copy holds 2
   entries. The holdout lock (`HOLDOUT_CONSUMED`) is enforced in code independently of the log.
9. **Costs.** Futures costs (2 bps, 1.25 EUR/lot) are optimistic for power futures and for 2022; equity spread
   references may be conservative for large caps. Neither direction changes a verdict (§5.5).
10. **External hedging figures** (§5.1) come from issuer disclosures and illustrate the mechanism; hedge ratios were not
    part of any test.

---

## Appendix A - Reproducibility

All studies run in the `bot-research` Docker profile; each writes a JSON summary (spec + hash, input checksums, code
commit, all aggregates) and regenerates its report (only the block between `MANUAL-BEGIN` / `MANUAL-END` is
hand-written).

```bash
# data layers (offline verification of checksums and schemas)
docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.commodity_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.futures_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.weather_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.benchmark_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.features.feature_store --leak-check

# studies (single real run each; re-running reproduces the frozen result)
docker compose --profile research run --rm bot-research python3 -m src.analysis.power_lead_lag_analysis
docker compose --profile research run --rm bot-research python3 -m src.analysis.css_lead_lag_analysis
docker compose --profile research run --rm bot-research python3 -m src.analysis.intraday_auction_impulse
docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine
docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine

# daily path: development reproduction only - the holdout is consumed and locked (exit 8)
docker compose --profile research run --rm bot-research python3 -m src.backtest.inner_walk_forward

# full test suite (549 passed at 404701a)
docker compose --profile research run --rm bot-research python3 -m pytest -q
```

JSON outputs: `data/fundamental/{lead_lag_summary, css_summary, intraday_summary, futures_summary, imbalance_summary,
ml_summary, ml_preflight}.json`; holdout report `holdout_trial_A1.json` (server). Specification hashes and commits:
Table 2.4.

## Appendix B - Notation

| Symbol | Meaning |
|---|---|
| $\tau$, $\mathcal{F}_\tau$ | decision time; information strictly published before $\tau$ |
| $e(x)$, $p(x)$ | event time and publication time of datum $x$ |
| $s_t$, $\beta$, $\alpha$ | log spread, hedge ratio, intercept (TRAIN estimates) |
| $t_{1/2}$, $\kappa$ | OU half-life, mean-reversion speed ($\kappa = \ln 2 / t_{1/2}$) |
| $z_t$, $W$ | rolling z-score and its window |
| $B(D)$, $x_T$ | baseload price of delivery day $D$; relative deviation from its moving average |
| CSS, CDS | clean spark / dark spread (EUR/MWh_el) |
| $\Delta_{w,k}(d)$ | window-mean forecast error (actual − DA forecast) of generation type $k$ |
| IC | daily cross-sectional Spearman information coefficient |
| $q$, $p_{\text{BH}}$ | FDR level; BH-adjusted p-value |
| $\operatorname{PSR}$, $\operatorname{DSR}$, $SR_0$, $N$, $T$ | probabilistic / deflated Sharpe ratio, deflation benchmark, number of trials, number of returns |
| $h$, $h_e$ | hedge ratio (§5.1) / embargo length (§3.2) |
| $c^{\text{rt}}$ | full round-trip cost |

## References

- Ardia, D., Guidotti, E. & Kroencke, T. A. (2024). Efficient estimation of bid-ask spreads from open, high, low, and
  close prices. *Journal of Financial Economics*, 161, 103916.
- Avellaneda, M. & Lee, J.-H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7),
  761-782.
- Bailey, D. H. & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3-44.
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest
  overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94-107.
- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to
  multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289-300.
- Corwin, S. A. & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices.
  *Journal of Finance*, 67(2), 719-760.
- Driscoll, J. C. & Kraay, A. C. (1998). Consistent covariance matrix estimation with spatially dependent panel data.
  *Review of Economics and Statistics*, 80(4), 549-560.
- Engle, R. F. & Granger, C. W. J. (1987). Co-integration and error correction: representation, estimation, and
  testing. *Econometrica*, 55(2), 251-276.
- Garman, M. B. & Klass, M. J. (1980). On the estimation of security price volatilities from historical data.
  *Journal of Business*, 53(1), 67-78.
- Gatev, E., Goetzmann, W. N. & Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage
  rule. *Review of Financial Studies*, 19(3), 797-827.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*,
  146(730), 1999-2049.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information
  Processing Systems*, 30.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36-52.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural
  Information Processing Systems*, 30.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees.
  *Nature Machine Intelligence*, 2, 56-67.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica*, 55(3), 703-708.
- Westfall, P. H. & Young, S. S. (1993). *Resampling-Based Multiple Testing*. Wiley.
- Commission Regulation (EU) No 543/2013 on submission and publication of data in electricity markets.
- Regulation (EU) No 1227/2011 on wholesale energy market integrity and transparency (REMIT), as amended by
  Regulation (EU) 2024/1106.
- Issuer disclosures cited in §5.1: ENGIE, *FY 2025 Databook* (26 February 2026); Fortum, *January-March 2026 Interim
  Report*; RWE, *Interim Report on the First Half of 2026*.

