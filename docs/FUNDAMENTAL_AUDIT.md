# Audit der Fundamental-Infrastruktur (Strom, Gas, CO₂, Wetter, Netz)

Stand 27.09.2026 · Branch `feature/fundamental-power-signals` (Basis `6bcf7dd`, `refactor/decay-stop-risk-engine`) ·
geprüft: Arbeitsbaum, alle 160 Commits aller Refs (`main`, `refactor/decay-stop-risk-engine`, `origin/*`, `stash@{0}`),
unerreichbare Objekte (`git fsck`), Reflog. **Keine Strategie-Evaluation, kein Kontakt mit Aktienrenditen,
`data/dsr_trial_log.json` unverändert.**

## 0. Kurzfazit

1. **Es liegen keine historischen Fundamentaldaten im Projekt.** Kein ENTSO-E-Cache (`data/cache/` fehlt lokal,
   die SQLite-Tabelle `entsoe_cache` existiert in keiner Datenbank), keine Wetter-Historie außer 90 Tagen eines
   Einzelpunkts. SMARD, EPEX, ERA5, Netzauslastung/Redispatch und Cross-Border-Flows kommen in der **gesamten
   Historie nicht vor** (0 Treffer). DWD nur indirekt über Open-Meteo `icon_seamless`.
2. **Aktive Kette (HEAD):** eine Preiszone (DE-LU) für alle Paare, „Clean“ Spark Spread **ohne CO₂**
   (Faktor 0,35 gesetzt, CO₂-Reihe nie übergeben), TTF=F-Futures statt EGSI-Spot, Wetter aus vier Einzelpunkten.
   Live-Telemetrie: 1.597 Signale (18.–25.09., 45 Paare), alle `HOLD`, **0 Vetos** – die Fundamental-Vetos wurden
   im Live-Betrieb nie ausgelöst.
3. **Der DA-/Gas-Lag, auf dem die CSS-Idee beruht, wurde nie auf echten Daten implementiert oder getestet.** Der
   einzige Lag der Historie wurde in `f69afe2` („Fix zero trade issue by introducing price-lag in mock data“) in die
   **synthetischen** Mock-Daten eingebaut – das damalige Signal fand also nur, was der Generator hineingelegt hatte.
4. **12 Legacy-Module wiederhergestellt** (Quarantäne `src/legacy_fundamentals/`, verbatim, provenienzgeprüft).
   Alle importierbar, alle 7 Fetcher liefern live Daten – aber mit schweren Datenfehlern (Abschnitt 3). **Keines
   ist als Research-Datenquelle verwendbar**; wiederverwendbar sind Konzepte, Zonen-Codes und API-Aufrufe.

## 1. Git-, Branch- und Stash-Audit

| Objekt | Befund |
|---|---|
| `main` / `origin/main` | `78a9030` (26.09.) – enthält alle Legacy-Fetcher noch |
| `refactor/decay-stop-risk-engine` | `6bcf7dd`; `752ed9f` + `6bcf7dd` **lokal, nicht gepusht** |
| Feature-Branches | `feat/entsoe-veto-oracle`, `feat/subsystem2-fundamental-veto`, `feat/eucss-subsystem2-validation`, `fix/spark-spread-sizing`, `feat/duckdb-persistence` … gemergt und gelöscht – Inhalt vollständig in `main` |
| `stash@{0}` | „WIP on main: 0fdee30 Add live data fusion“ (14.09.): `main.py` (Datenfusion), `patch.py` (patcht `src/ingestion/entsoe_client.py` – Pfad existierte nie), **eigene `entsoe_client.py`-Variante** → wiederhergestellt |
| Unerreichbar | 1 dangling blob `79bfa43` = alte `energy_bot.db` (orders/positions/trade_history, keine Fundamentaltabellen) |
| Löschereignis | `5b4ea5c` (26.09., „institutional-grade risk engine“): 44 Dateien gelöscht, u. a. alle Legacy-Fetcher; `2d7e2b3` (22.09.): `src/app.py`, `live_engine.py`, `scheduler.py` |

Begriffssuche über alle Diffs (`git log --all -i -G <term>`):

| Begriff | Commits |
|---|---|
| smard, epex, era5, previous-runs, crossborder, query_wind_and_solar, EGSI, Netzauslastung/grid_load | **keine** |
| dwd / icon_seamless | `f097395`, `5b4ea5c` |
| archive-api (Open-Meteo) | `e088c94`, `005b6d8`, `8cc78f0`, `5b4ea5c` |
| query_load / query_generation_forecast | `3b0048d` … `f3eb77f`, Stash, `5b4ea5c` |
| EIC `10Y1001A1001A82H` (DE-LU) | `7e2026e` (Veto-Oracle), `5b4ea5c` |

## 2. Aktive Komponenten auf HEAD

| Modul | Quelle / Abdeckung | Cache | Verbraucher | Befund |
|---|---|---|---|---|
| `data_fetchers/cached_entsoe.py` | ENTSO-E DA-Preise, **nur DE_LU**; 15-min → Stundenmittel | Parquet `data/cache/entsoe_de_lu_day_ahead.parquet` (lokal nicht vorhanden) | `hourly_job`, `compare_subsystems --css-source entsoe`, `app.py` | sauber (typisiert, fail-loud, atomarer Write); live ✅ |
| `data_fetchers/gas_fetcher.py` | yfinance `TTF=F` Tagesbars | – | `app.py` | NY-Mitternachts-Stempel → 00:00 UTC für ein erst ~17:30 CET bekanntes Settlement: **~17 h Look-Ahead im Dashboard-CSS** |
| `data_fetchers/multi_region_weather.py` | Open-Meteo Forecast, `icon_seamless`, 14 d Historie + 2 d Prognose, 4 Punkte | RAM 30 min | `weather_veto`, `app.py` | Cluster = je **ein** Gitterpunkt; `NORDICS_ALPS` liegt bei 60° N / 10° O (Südnorwegen), nicht in den Alpen; Prognosefenster reicht nur bis Ende morgen UTC (~38 h, nicht 48 h) |
| `features/polars_spark_spread.py` | CSS = P − G/0,55 − CO₂·f; z über 168 **Zeilen** | – | `hourly_job`, Research, Dashboard | Live ohne CO₂-Reihe → CO₂-Term = 0; Inner-Join mit TTF auf dem Aktien-Grid → 168 Zeilen ≈ 2–3 Wochen, nicht 168 h |
| `features/weather_veto.py` + `exposure_matrix.py` | Paar-Differenz des 48h-Erzeugungsindex | – | `hourly_job`, Research | Gewichte handgesetzt (nicht kalibriert); nur 10 Ticker (7 im EUR-Universum), `ENEL.MI` → `FRANCE_CENTRAL`; Research nutzt realisiertes Wetter als Prognose (Look-Ahead, dokumentiert) |
| `research/compare_subsystems.py` | Open-Meteo **Archiv** (realisiert), CSS-Proxy (Aktienkurse als „Strompreis“) oder ENTSO-E | – | Walk-Forward-Studien | Default-CSS = Aktien-Proxy; Archiv nicht point-in-time (s. 6) |
| `execution/hourly_job.py` | Veto-Kette Cap → Spread → CSS (fehlend = Veto) → Wetter | DuckDB | Live | CSS-Veto global (DE-LU) für jedes Paar, unabhängig von dessen Zonen |

## 3. Legacy-Komponenten (wiederhergestellt nach `src/legacy_fundamentals/`)

Live-Smoke-Test 27.09.2026 10:16 UTC (`python -m src.legacy_fundamentals.smoke_live`): **7/7 Fetcher liefern Daten.**

| Modul (Herkunft) | Funktion | Live | Befund (in `tests/test_legacy_fundamentals.py` festgeschrieben) |
|---|---|---|---|
| `entsoe_client.py` (main, `84f7b80`) | DE-LU DA-Preis + Lastprognose + Erzeugungsprognose, inkrementeller SQLite-Cache `entsoe_cache` | ✅ 289 Zeilen | `query_generation_forecast` liefert nur `Actual Aggregated` → `wind_mw` = 15.000, `solar_mw` = 0 in **100 %** der Zeilen; `residual_load_mw` ist die **Gesamt**-Lastprognose (Differenz live 0,0 MW); NaN-Preise werden als 50 €/MWh **in den Cache geschrieben**; breites `except` |
| `entsoe_client_stash.py` (`stash@{0}`) | DA-Preise + „Residuallast“ | ✅ 289 | „Residuallast“ = realisierte Last − **gesamte** Erzeugungsprognose (≈ Import-/Exportsaldo, Median live ≈ 5,9 GW), mischt Ist und Prognose |
| `veto_oracle.py` (main, `7e2026e`) | Ticker → EIC-Zone, Heartbeat, Veto | ✅ | **Stub: vetoet nie**, fail-open bei API-Ausfall; EIC für `ENEL.MI` (`10YIT-1001A00090`: *Invalid country code*) und `ORSTED.CO` (`10Y1001A1001A796`: *NoMatchingData*) für DA-Preise ungültig |
| `weather_client.py` (main, `e088c94`) | Open-Meteo-Archiv, ein Punkt (51,17° N / 10,45° O) | ✅ 192 | Archiv liefert 13 Stunden **nach** dem Abrufzeitpunkt (Modellfüllung, später revidiert) → nicht point-in-time |
| `gas_carbon_client.py` (main, `1fccf77`) | `TTF=F` + „EUA“ | ✅ 22 | „EUA_Carbon“ ist **KRBN** (USD-ETF); synthetische Konstanten 35/65 bei leerem Yahoo; `bfill` |
| `co2_fetcher.py` (main, `064f286`) | EUA über `CFI.F` / `ECF=F` / `KRBN` | ✅ 10 | `CFI.F` = 266 → „normalisiert“ durch **÷ 3** auf 88,67 (willkürlich); `ECF=F` leer |
| `aligned_dataset.py` (main, `064f286`) | 1h-Grid Power/TTF/CO₂/RWE/DAX | ✅ 121 | `ffill().bfill()` → führende Lücken mit Zukunftspreisen; CO₂-Fallback 70 € statisch |
| `spark_spread.py` (main, `83bd44d`) | pandas-CSS (Vorgänger der Polars-Engine) | offline | Gas per `bfill` in frühere Stunden kopiert |
| `stress_index.py` (main, `8aeedac`) | Stress-Index (CSS-z, Residuallast-z, Gas-Momentum, Wind-Surprise) | offline | Wind-Surprise nutzt `bfill` des Rolling-Mean: Stunde 0 reagiert auf Stunde 23 |
| `signals.py` (main, `343a885`) | CSS + Residuallast-z → Stromrichtung | offline | CO₂ = 35 konstant, wenn Spalte fehlt; lief nur auf Mock-Daten |
| `day_ahead_directional.py` (main, `239aedc`) | T+1-Regime (Dunkelflaute/Peak → Long RWE) | offline | Schwellen ad hoc, nie validiert |
| `backtest_day_ahead.py` (main, `239aedc`) | T+1-DA-CSS-z → Long RWE am Vortag | offline (synthetisch) | Tagesaggregation in **UTC**: 22–24 Uhr UTC gehören zum *nächsten* Liefertag (CEST), dessen Auktion erst am Folgetag veröffentlicht wird → **Leakage von 2/24 h** (Test belegt) |

Bewusst **nicht** wiederhergestellt (einsehbar mit `git show main:<pfad>`): `data_fetchers/mock_generator.py` und
`src/fetch_backtest_data.py` (synthetische Strompreise – Sinus + Rauschen „5-Jahres-Simulation“ → `energy_bot_backtest.db`),
`backtest/backtest_5asset.py` (handelt den CSS selbst, `bfill`, statisches CO₂), `features/stress_indicator.py` (ATR/RVOL,
nicht fundamental), `models/signal_engine.py`, `research/vbt_grid_search.py`, `walk_forward.py`, `stress_test.py`,
`vectorized_engine.py` (Legacy-Research mit CSS-Veto, ersetzt durch `compare_subsystems`).

## 4. Physische Datenbestände

| Datei | Umfang | Inhalt | Status |
|---|---|---|---|
| `data/raw/real_weather_data.csv` | 2.184 h, 15.06.–13.09.2026 | Wind 100 m, Globalstrahlung; ein Punkt DE-Mitte | echt, aber nicht point-in-time; ungeeignet für Veto-Research |
| `data/raw/mock_market_data.csv` | 2.184 h, gleicher Zeitraum | Strom/Gas/Last **synthetisch** (Seed 42, 2h-Lag eingebaut), Wind/Solar = Wetter × Faktor | **synthetisch – nicht verwenden** |
| `data/raw/real_gas_carbon_prices.csv` | 250 Tage, 15.09.2025–11.09.2026 | `gas_price_eur_mwh` = TTF=F (NY-Stempel), `carbon_price_eur_ton` = **KRBN** (USD, Schlusskurse identisch verifiziert) | falsch etikettiert |
| `data/raw/real_stock_prices.csv` | 250 Tage | RWE/ENGIE/VERBUND/FORTUM/EON Open/Close | Aktien, nicht fundamental |
| `data/processed/market_signals*.csv`, `backtest_results.csv` | je 2.184 h | aus Mock-Daten abgeleitet | synthetisch |
| `data/processed/optimization_results.csv` | 36 Gridpunkte | bester Sharpe **15,23** – auf Mock-Daten | Illusion, verwerfen |
| `data/energy_bot.db` | 3 Tabellen, 0 Zeilen | orders/positions/trade_history | **keine** `entsoe_cache`-Tabelle |
| `data/trading_bot.duckdb` | `hourly_signals` 1.597 Zeilen | 18.–25.09.2026, 45 Paare, alle HOLD, 0 Vetos | Live-Telemetrie, keine Fundamentalreihen |
| `data/daily/2026-09-27/` | 125.175 Zeilen | Aktien-OHLCV 1d, 39 Ticker ab 2014 | nicht fundamental |
| `data/cache/` | – | fehlt lokal (gitignored) | ENTSO-E-Cache höchstens auf dem Server |

## 5. Zonen-Mapping Strompreiszone ↔ Versorger

Historisch existierten drei unabhängige, inkonsistente Abbildungen – verwendet wurde live keine davon für Preise
(CSS immer DE-LU):

1. `veto_oracle.EIC_MAP` (gelöscht, 8 Ticker) – die einzige echte Zonen-Zuordnung.
2. `exposure_matrix.UTILITY_EXPOSURE` (aktiv, 10 Ticker) – Wetter-Cluster + Gewichte, keine Preiszonen.
3. `daily_universe.EU_UTILITY_UNIVERSE` (aktiv, 25 Titel) – nur Länderkennzeichen.

DA-Abfrage live geprüft (entsoe-py 0.8.1, 15-min-MTU überall): **funktionieren** `DE_LU, FR, ES, PT, AT, BE, NL, FI,
IT_NORD, IT_CNOR, IT_CSUD, IT_SUD, IT_SICI, IT_SARD, IT_CALA, DK_1 (10YDK-1--------W), DK_2, NO_1, SE_3`;
**scheitern** die Legacy-EICs `10YIT-1001A00090` (IT) und `10Y1001A1001A796` (DK).

| Ticker (EUR-Universum) | Land | Legacy-EIC | Wetter-Cluster | Heimatzone (Vorschlag, vor Datenkontakt zu registrieren) |
|---|---|---|---|---|
| RWE.DE, EOAN.DE | DE | DE-LU ✓ (beide) | NORTH_SEA (nur RWE) | `DE_LU` |
| ENGI.PA | FR | FR ✓ | FRANCE_CENTRAL | `FR` |
| IBE.MC, ELE.MC, NTGY.MC, SLR.MC | ES | ES ✓ (nur IBE) | IBERIA (nur IBE) | `ES` |
| EDP.LS, EDPR.LS | PT | PT ✓ (nur EDP) | IBERIA (nur EDP) | `PT`/`ES` (MIBEL-Kopplung); EDPR stark international |
| VER.VI, EVN.VI | AT | AT ✓ (nur VER) | NORDICS_ALPS (nur VER; Punkt in Norwegen) | `AT` |
| FORTUM.HE | FI | – | NORDICS_ALPS | `FI` (+ SE/NO-Hydro) |
| ENEL.MI, A2A.MI, IRE.MI, ACE.MI, HER.MI, ERG.MI | IT | ✗ ungültig (nur ENEL) | FRANCE_CENTRAL (nur ENEL) | `IT_*` – sieben Zonen, Zuordnung je Erzeugungsschwerpunkt offen |
| TRN.MI, SRG.MI, IG.MI, RED.MC, ENG.MC, ELI.BR, RENE.LS | IT/ES/BE/PT | – | – | regulierte Netze: geringe direkte DA-Exposition (Hypothese) |

**Nachtrag 27.09.2026:** Die Zuordnung ist als `src/data/power_zone_mapping.py` registriert (vor jedem Kontakt
Strompreis ↔ Aktie), siehe §9. Abweichend vom Vorschlag oben: IT-Titel nach Erzeugungsschwerpunkt (A2A/IRE/HER
→ `IT_NORD`, ACE → `IT_CSUD`, ERG → `IT_SUD`), EDPR → `ES` (Sitz Madrid), Netze als `reference` ohne direkte DA-Exposition.

## 6. Kausales Timing (Event-Time vs. Publish-Time)

| Reihe | Veröffentlichung | Befund im Code |
|---|---|---|
| DA-Preise Liefertag D | D−1 ≈ 12:45 CET (alle MTUs) | HEAD korrekt dokumentiert; Legacy-UTC-Tagesaggregation leakt 1–2 h von D+1 |
| DA-Last-/Wind-/Solarprognose | laut Transparenz-VO 543/2013 D−1 (Last bis 2 h vor DA-Gate-Closure, Wind/Solar bis 18:00) | nie korrekt abgerufen (A71 statt A69) |
| TTF=F Tages-Settlement | Handelstag ≈ 17:30 CET | als 00:00 UTC desselben Tags gestempelt (Dashboard-Look-Ahead) |
| Open-Meteo Archiv | laufend überschrieben | nicht point-in-time; Research-Wetterveto = perfekte Prognose |
| Open-Meteo Previous-Runs | Prognosen D−1/D−2 archiviert | geprüft: Werte ab 03/2024 (`icon_seamless`, `ecmwf_ifs025`), 01/2024 leer |
| Open-Meteo Historical-Forecast | Kurzfrist-Stitching | `icon_seamless`/`ecmwf_ifs025`: 2021/2022 leer, 06/2024 vorhanden; `best_match` ab 2021 (Modellmix) |

## 7. Wiederherstellung auf diesem Branch

- `src/legacy_fundamentals/`: 12 Module verbatim; einzige Änderungen sind 5 dokumentierte Importzeilen
  (`src.utils.config` → `_paths`-Shim, `co2_fetcher` → Paketkopie), SHA-256 je Originalblob in `PROVENANCE.json`.
- Quarantäne-Regeln (`__init__.py`): kein Import aus Live/Research (per AST-Test erzwungen), keine In-place-Fixes
  (Provenienztest), `backtest_day_ahead` nie auf echten Daten ohne registrierten DSR-Trial.
- `tests/test_legacy_fundamentals.py`: 40 Offline-Tests – 26 Provenienz/Isolation/Import, 14 Verhaltenstests,
  davon 12 Defekt-Charakterisierungen. Mutationscheck: manipulierte Datei bzw. verbotener Import lassen die Suite rot werden.
- `src/legacy_fundamentals/smoke_live.py`: Live-Plumbing-Check, schreibt nur in ein Temp-Verzeichnis.
- `requirements.txt`: `python-dotenv` (Import-Abhängigkeit von `entsoe_client`).
- Gesamtsuite: **226 passed** (186 bestehend + 40 neu), Python 3.12.14, pandas 3.0.6, entsoe-py 0.8.1.

```bash
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_legacy_fundamentals.py
docker compose --profile research run --rm bot-research python3 -m src.legacy_fundamentals.smoke_live --report /tmp/smoke.json
```

## 8. Bewertung und Reintegrationspfad

1. **Neu bauen statt reaktivieren.** Ein neues Modul (z. B. `src/fundamentals/entsoe_zonal.py`) sollte je Zone
   DA-Preise, Lastprognose (A65) sowie Wind- und Solarprognose (A69, `query_wind_and_solar_forecast`) mit einer
   **Publish-Time-Spalte** persistieren; Residuallast = Last − Wind − Solar, point-in-time gejoint.
2. **CO₂ und Gas-Spot brauchen eine echte Quelle.** Yahoo hat kein verlässliches EUA (ECF=F leer, CFI.F ≠ EUA, KRBN =
   USD-ETF) und kein EGSI; die Projektspezifikation (EGSI) ist im Code nie umgesetzt worden. Entscheidung über einen
   Datenanbieter (EEX/ICE) steht aus.
3. **Wetter nur kausal:** Previous-Runs-API – deckt damit nur ~2,5 Jahre ab; ein Veto-Test über 2014–2026 ist mit
   frei verfügbaren Prognosearchiven nicht möglich.
4. **Zonen-Exposition vorab registrieren** (Ticker → Zonen + Gewichte, aus Geschäftsberichten), bevor Preise
   gegen Aktien gelegt werden.
5. **Statistische Power:** Der Holdout A1 hatte 7 Trades in 6,7 Jahren. Ein Veto, das Trades nur *entfernt*, ist auf
   dieser Basis nicht validierbar. Jede Fundamental-Hypothese (Veto oder Signal) ist ein neuer Trial (N = 6 ff.) und
   braucht einen Forward-/Paper-Test, da 2020–2026 für die EUR-Namen verbraucht ist.
6. **Sofort behebbar (eigener Commit, eigener Test):** fehlende CO₂-Übergabe im Live-CSS, Dashboard-Gas-Stempel,
   z-Fenster in Stunden statt Zeilen.

## 9. Neuaufbau Schritt 1: ENTSO-E Day-Ahead-Preise (27.09.2026)

Neue Module `src/data/entsoe_fetcher.py` und `src/data/power_zone_mapping.py` (Details, Schema, Regeln: DOCUMENTATION.md
§4f). Legacy-Quarantäne und Live-`cached_entsoe.py` unverändert; kein Signal, kein Veto, kein Kontakt mit Aktienrenditen,
`data/dsr_trial_log.json` unverändert.

Live-Befunde, die Punkt 8.1 präzisieren:
- Die EICs der Aufgabenstellung liefern keine A44-Preise: `10Y1001A1001A83F` ist Deutschland (Land), `10YIT-GRTN-----B`
  die italienische Regelzone. Verwendet: DE-AT-LU `10Y1001A1001A63L` bis Liefertag 2018-09-30, danach DE-LU
  `10Y1001A1001A82H` (lückenloser Wechsel 2018-09-30 22:00 UTC); Italien = Referenzzone `IT_NORD` `10Y1001A1001A73I`.
- **2014 ist bei ENTSO-E nicht verfügbar:** DE-AT-LU, FR, IT_NORD ab Liefertag 2015-01-05, ES ab 2014-12-11, PT ab
  2014-12-10. Diese Stunden stehen als NaN (`quality = "missing"`) in den Dateien - keine Ersatzwerte (die Legacy-50-€-
  Defaults aus §3 gibt es hier nicht).
- DE-LU-Dokumente enthalten zusätzlich Sequenz 2 (lokale 15-min-Auktion mit anderen Preisen); nur SDAC (Sequenz 1)
  wird übernommen. Wer `query_day_ahead_prices` ohne Sequenzfilter nutzt, mischt beide Auktionen.
- Der Veröffentlichungszeitpunkt ist nicht Teil der API-Antwort; `published_by_utc` (D−1 13:00 CET/CEST) und
  `gate_closure_utc` (D−1 12:00) sind aus dem Auktionsplan abgeleitet und DST-korrekt - damit ist die in §3 belegte
  UTC-Tages-Leakage von `backtest_day_ahead` strukturell ausgeschlossen (`load_power_prices(..., as_of=t)`).

Ergebnis (Liefertage 2014-01-01 → 2026-09-25, 111.623 Stunden je Zone): DE_LU, ES, FR, IT_NORD, PT vollständig ab
Datenbeginn - einzige Lücken nach Datenbeginn: PT 2015-03-27 und 2015-09-13 (ganze Tage, 48 h, bleiben NaN); keine
Stunde brauchte einen Forward-Fill. Unabhängiger Abgleich mit `entsoe-py` 0.8.1 über 20 Zonenjahre: centgenau identisch
bis auf ein Artefakt von `entsoe-py` an seiner internen Jahresgrenze (erste Stunde des 31.12.). Plausibilität gegen
bekannte Ereignisse: FR 2.987,78 €/MWh (04.04.2022), ES 700 (08.03.2022), IT_NORD 871 (29.08.2022), DE-LU −500
(02.07.2023) und 936,28 (Dunkelflaute 12.12.2024).

Offen (nächste Schritte laut §8): Last-/Wind-/Solarprognosen (A65/A69) mit Publish-Time, echte Gas-/CO₂-Quellen,
Mehrzonen-Gewichte je Ticker, jede
Fundamental-Hypothese als neuer DSR-Trial (N ≥ 6) mit Forward-Test.

**Schritt 2 (27.09.2026):** AT, BE, FI, IT_CSUD, IT_SUD geladen (`--zones AT BE FI IT_CSUD IT_SUD`, identischer Code) -
alle 10 Zonen im Manifest, `--verify` grün, **alle 25 EUR-Titel auf einer aktiven Zone** (`DOWNLOAD_ZONES` = 10 Zonen,
Import-Check in `power_zone_mapping`). Datenbeginn 05.01.2015 (FI 12.12.2014), keine Lücke nach Datenbeginn außer FI
13.-16.12.2014; AT verwirft wie DE_LU 2 827 Sequenz-2-Serien. Abgleich mit `entsoe-py` 0.8.1 (je Zone 03/2016, 08/2022
und 10/2025 = 15-min-Ära): centgenau identisch auf allen vollständigen Stunden.

**Schritt 3 (27.09.2026):** `src/analysis/power_lead_lag_analysis.py` - Lead-Lag- und Event-Study-Modul DA-Preis ↔
EUR-Versorger (explorativ, kein DSR-Trial). Spezifikation `v1-2026-09-27` (SHA-256 `bfe26bdd…`) vor dem ersten Lauf
auf echten Aktienrenditen committet (blind); bisher nur Plumbing-Lauf mit synthetischen Aktienkursen. Details
DOCUMENTATION.md §4g.

**Schritt 4 (27.09.2026) - erster und einziger Lauf auf echten Daten:** kein belastbarer Lead-Lag. 0/500 Einzel-
Korrelationen und 0/40 Event-Study-Gruppentests BH-signifikant; gepoolt (Rohrenditen) T+1…T+3 alle |t| < 1.2; Tag-0-Reaktion auf
Spikes/Drops ≤ 0.07 %; CAR [−1,+5] Spikes: Erzeuger +0.27 %, Netze −0.29 %; Drops −0.14 % / +0.04 % (alle |t| < 1.8).
Der einzige nominale Gleichlauf (negativ, Lag 0) ist im Placebo Lag −1 gleich stark und nur 2020-2026 vorhanden →
Krisen-Regime, kein Informationsvorsprung der Auktion. Kein Signal, kein Veto, kein Trial. Bericht:
`docs/POWER_LEAD_LAG_RESULTS.md`.

**Schritt 5 (27.09.2026) - Gas/CO₂/Kohle + Clean Spark/Dark Spread + Margen-Lead-Lag:** §8.2 teilweise gelöst.
`src/data/commodity_fetcher.py` ersetzt die Legacy-Quellen (KRBN, CFI.F ÷ 3, Konstanten 35/65/70): TTF = `TTF=F` (EUR,
erst ab 23.10.2017 frei verfügbar), EUA = SendeCO2 (EUR, 2014-2026, gegen ICAP im Median 0,29 % gleich), Kohle API2 =
`MTF=F` (USD → EUR über EZB-Kurs, bis 26.12.2025); ffill ≤ 3 Handelstage, Settlement ab 18:00 CET, strikter As-of-Join.
`src/analysis/clean_spark_spread.py`: CSS/CDS je Zone stündlich/täglich, Brennstoff = Schlusskurs vor dem Auktionstag.
Einziger Lauf der vorab registrierten Studie (`8e1b2db`): **kein belastbarer Margen-Lead-Lag** - 0/400 Korrelationen,
0/50 Event-Gruppentests BH-signifikant; gepoolt T+1…T+3 alle |t| < 1,4. EGSI-Spot und TTF vor 2017 bleiben offen
(kostenpflichtige Quelle). Bericht: `docs/CLEAN_SPARK_SPREAD_RESULTS.md`, DOCUMENTATION.md §4h.

**Schritt 6 (27.09.2026) - Frontier 1: Intraday Post-Auction Impulse (13:00-17:30 CET):** `src/data/intraday_fetcher.py`
(yfinance 1h, 730 Tage, + offizielle Tagesbars; Europe/Berlin, Bars wie geliefert, Merge statt Überschreiben, Manifest)
und `src/analysis/intraday_auction_impulse.py` (Spezifikation `intraday-v1-2026-09-27`, SHA-256 `cfe622f3…`, vor dem
ersten Lauf in `9abe9bd` committet). Datenbefunde: VER.VI stempelt hh:55 (Einstieg frühestens 13:55), EDP.LS fehlt die
erste Handelsstunde, der letzte 1h-Bar enthält auf 6 von 8 Plätzen keine Schlussauktion (→ offizielle Tagesbars für
Open/Close). Einziger Lauf auf echten Renditen: **kein Impuls** - E1 (13:00) → Schluss 17:30 signiert −1.4 bps je Trade
(t −0.01, 95 %-KI [−6.1, +6.1] bps) bei 45 bps Rundreisekosten; 1 503 Ereignisse, alle vier Varianten FAIL, 0/14
Titel-Tests BH-signifikant, Placebo und Kontrolle unauffällig. Kein Signal, kein Veto, kein Trial. Bericht:
`docs/INTRADAY_IMPULSE_RESULTS.md`, DOCUMENTATION.md §4i.

**Schritt 7 (27.09.2026) - Frontier 2: Commodity-Futures-Spread-Engine (TTF / EUA / Kohle / Power-Proxy):**
`src/data/futures_fetcher.py` (offline aus den verifizierten Stores: TTF- und API2-Front-Month mit neutralisierten
Roll-Fenstern, EUA-Spot als Front-Dec-Proxy, DE-LU-Day-Ahead-Baseload als Power-Proxy mit `tradeable = False`) und
`src/analysis/commodity_futures_engine.py` (Spezifikation `futures-v1-2026-09-27`, SHA-256 `160a46aaf721…`, vor dem
ersten Lauf in `7ecc8fd` committet). Datenbefunde: TTF=F ist am Kontraktende gestückelt (2019: +12 bis +32 % am letzten
Handelstag des Monats), SendeCO2 ist Spot (Carry-Sägezahn gegen ICAP, 2023-2026 bis −3,3 %), **im Repository gibt es
keine Power-Futures**. Einziger Lauf auf echten Kursen: **kein handelbarer Edge, alle drei Familien FAIL**. CSS/CDS:
Sharpe 1,5-1,8, aber 98-103 % des Brutto-PnL stammen aus dem nicht handelbaren Day-Ahead-Leg (ACF Lag 1/2 −0,13/−0,19,
t½ des CSS 2,4 Tage). Die handelbaren Legs derselben Trades liegen bei Sharpe −0,44 bis +0,33. TTF↔EUA: nicht
kointegriert (EG-p 0,33), Sharpe −0,29 bis −0,36 (FULL), TEST −0,19, schon ohne Kosten negativ. Kein Signal, kein
Veto, kein Trial. Offen: EEX-Phelix-DE-Settlements und TTF je Kontrakt (kostenpflichtig) für einen echten
Futures-CSS-Test. Bericht: `docs/COMMODITY_FUTURES_RESULTS.md`, DOCUMENTATION.md §4j.

**Schritt 8 (28.09.2026) - Frontier 3: Renewable Imbalance & Grid Shock Engine (Wind/Solar Prognose vs. Ist):**
`src/data/imbalance_fetcher.py` (ENTSO-E A75 Ist je Erzeugungstyp vs. A69 Day-Ahead-/Intraday-Prognose, DE_LU/ES/FR,
Liefertage 2018-01-01 → 2026-09-25, stündlich, Veröffentlichungsgrenzen nach VO 543/2013: Prognose D−1 18:00, Ist
≤ 1 h nach der MTU; Rohcache-Stand 28.09.2026) und `src/analysis/renewable_imbalance_engine.py` (Spezifikation
`imbalance-v1-2026-09-28`, SHA-256 `7f7d67322393…`, vor dem ersten Lauf in `d43cdf3` committet). Datenbefunde: die
Gebotszone DE-LU hat A75/A69 erst ab 01.10.2018 → `DE_LU` = Deutschland (`10Y1001A1001A83F`) durchgehend (LU < 1 %);
A75 enthält je Typ und Jahr eine Verbrauchsreihe (`outBiddingZone_Domain`), die verworfen wird; ES/FR wechseln 2025 von
60- auf 15-min-MTU; FR-Offshore erst ab 05/2023. Einziger Lauf auf echten Renditen: **kein handelbarer Impuls** -
0/25 Urteile PASS, 0/136 BH-Tests (Roh- wie Überrendite); EOD T+1/T+2 brutto −17 … +55 bps, netto 19/20 negativ; der
größte EOD-Kandidat (A/Offshore, long RWE/VER) ist nicht richtungsspezifisch (Gegen-Schock +46.7 bps, t 2.35); die
nominal größten 1h-Schätzer (B/Wind +55.9 bps, t 2.70, 32 Trades) sind Sektordrift und nicht robust; die einzige
systematische Reaktion ist gleichzeitig (Tag 0: +27 … +39 bps) und vor der ENTSO-E-Veröffentlichung eingepreist. Kein
Signal, kein Veto (auch kein Wetter-Veto), kein Trial. Bericht: `docs/RENEWABLE_IMBALANCE_RESULTS.md`,
DOCUMENTATION.md §4k.

**Schritt 9 (29.09.2026) - Modul A: Multi-Factor Feature Store & LightGBM Regime Engine:** zwei neue Datenlayer
schließen Lücken aus §4 und §8.3: `src/data/weather_fetcher.py` (Open-Meteo-Archiv, `models=era5`, Tagesmittel 2 m je
**lokalem** Tag an 14 registrierten Metropolpunkten → 10 Zonen, Bevölkerungsgewichte, 2012-01-01 → 2026-09-23,
verfügbar Tagesende + 1 h; ERA5 ist Reanalyse, nicht der Stand von d + 1 - dokumentierte Einschränkung; Download auf dem
Mac, weil das Cloud-Kontingent erschöpft war) und `src/data/benchmark_fetcher.py` (EXH9.DE = STOXX 600 Utilities ETF,
EXSA.DE = STOXX 600 ETF, Total Return über die Snapshot-Pipeline; Yahoo führt kein `^SX6P`). `src/features/feature_store.py`
führt alle Stores zu einem Point-in-Time-Panel T × 25 Titel (37 Features, Entscheidung T 17:15 CET/CEST, je Familie
strikt as-of mit Veraltungsgrenze; Strom = Liefertag T+1, Imbalance = Tag T) und einer stündlichen Zonen-Tabelle
zusammen; ein Perturbations-Check auf echten Daten (alle Inputs ab einem Stichtag verfälscht) lässt alle vorher
entschiedenen Zeilen bitgleich. `src/analysis/ml_alpha_engine.py` (Spezifikation `ml-v1-2026-09-29`, SHA-256
`709d70e14631…`, vor dem ersten Fit auf der echten Zielgröße in `f9b6fce` committet): LightGBM-Regressor/-Classifier und
Ridge auf FUND / CTRL / ALL, Purged K-Fold + Purged Group TS Split (DEV 60 %), Walk-Forward (HOLD 40 %), Rotations-Null
(200 Refits), SHAP mit Null-Importance (FWER) und Interaktionen, 8 + 1 Regime. Einziger realer Lauf: **kein
fundamentaler Informationsgehalt** - 0/6 Urteile PASS; FUND-IC +0.0022 (t 0.24, p_perm 0.22), ALL − CTRL +0.0031
(t 0.31); die schwache ALL-Struktur (IC +0.0137, t 1.63) stammt aus den Aktien-Kontrollen (Sektor-/Markttrend);
0/37 Features, 0/666 Interaktionen, 0/27 Regime-Zellen; Strategie-Sicht netto −69.9 bps je Tag (T+1-Umschlag bei
45 bps Rundreise strukturell unwirtschaftlich). Kein Signal, kein Veto, kein Trial; `data/dsr_trial_log.json`
unverändert. Bericht: `docs/ML_FEATURE_STORE_RESULTS.md`, DOCUMENTATION.md §4l.
