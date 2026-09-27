# Frontier 2: Commodity Futures Spread Engine (TTF / EUA / Kohle / Power-Proxy)

Erzeugt 2026-09-27T19:34:14+00:00 von `src/analysis/commodity_futures_engine.py` · Code-Commit `7ecc8fdad3` · Spezifikation `futures-v1-2026-09-27` (SHA-256 `160a46aaf721ba3a`) · Futures-Datei SHA-256 `296216063633b56d` · Tabellen generiert (`data/fundamental/futures_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.

**Explorativer Dev-Backtest, kein registrierter DSR-Trial:** `data/dsr_trial_log.json` unverändert; DSR bei N = 14 (5 registrierte Trials des Server-Logs + 9 Varianten dieser Studie), V[SR] = max(Streuung über die Varianten, 1/(T−1)). Spezifikation vor dem ersten Lauf auf echten Kursen committet (blind).

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (27.09.2026, von Hand)

**Kurzfassung: kein handelbarer Futures-Spread-Edge - alle drei Familien FAIL.** CSS und CDS zeigen Sharpe 1.5-1.8,
aber praktisch der gesamte PnL stammt aus dem Power-Leg, und der ist Day-Ahead-Spot, also nicht handelbar. TTF ↔ EUA, der
einzige voll handelbare Spread, ist nicht kointegriert (EG-p 0.33) und verliert in jedem Fenster, schon vor Kosten.
Einziger Lauf auf echten Kursen: Code-Commit `7ecc8fd` (Vorab-Registrierung, Spezifikation `160a46aaf721…`
unverändert), 2 175 Handelstage 2018-01-02 → 2026-09-25, 9 Varianten; TRAIN bis 2023-03-28, Embargo 121 Handelstage,
TEST 2023-09-25 → 2026-09-25 (CDS bis 2025-12-31).

**1. CSS / CDS (Power = DE-LU Day-Ahead-Baseload): scheinbares Alpha eines Spotpreises - nicht handelbar.**
- FULL netto +11.0 bis +15.7 Mio. EUR auf 1 Mio. EUR Kapital (Sharpe 1.49-1.79, Trefferquote 71-82 %); TEST mit W* = 120:
  CSS Sharpe 1.73, CDS 1.56, PSR ≥ 99 %, DSR 55.6 % / 43.7 % (N = 14; SR0 = 1.66, hochgetrieben durch die Streuung
  zwischen CSS/CDS und TTF↔EUA). Urteil FAIL an `tradeable` (vorab registriert) und am DSR.
- Leg-Zerlegung (Abschnitt 6): Der Power-Leg liefert 98-103 % des Brutto-PnL jeder Variante (css_W20: +15.42 Mio. von
  +15.40 Mio.; Gas + EUA zusammen −17 k). Die handelbaren Legs derselben Trades erreichen netto Sharpe −0.44 bis +0.33
  (FULL) bzw. −1.17 bis +0.35 (TEST) - nachträgliche Auswertung, nicht vorab registriert. Kosten spielen keine Rolle
  (Break-even-Spread der W*-Varianten 1 300-1 650 bps je Leg): Das ist kein Kostenproblem, sondern ein Messartefakt.
- Mechanik: Day-Ahead-Strom ist nicht lagerbar; Wochenrhythmus und Wetter lassen ihn binnen Tagen revertieren (ACF der
  Tagesänderungen Lag 1 / 2: Power −0.13 / −0.19, CSS-Einheit −0.17 / −0.24; OU-t½ auf TRAIN: CSS 2.4, CDS 6.6 Tage -
  Time Stop 6 bzw. 17 Tage). Jede Tagesänderung vergleicht zwei verschiedene Lieferprodukte; niemand kann den Preis des
  Liefertags t halten, bis er revertiert. Ein Power-Future (Phelix-DE Base Month / Quarter / Cal) preist den Mittelwert
  über seinen Lieferzeitraum, seine Tagesänderungen tragen diese Reversion nicht. Die CSS/CDS-Zahlen sind deshalb die
  Rendite eines Trades, den es nicht gibt - keine Obergrenze für einen echten Futures-Spark-Spread.
- Lehre für das Protokoll: Ohne das Handelbarkeits-Flag hätte der „Power-Proxy“ Sharpe 1.7, 77 % Trefferquote und
  > 1 000 bps Kostenpuffer gezeigt. Genau diese Illusion soll die Vorab-Registrierung abfangen.

**2. TTF ↔ EUA (voll handelbar): kein Mean-Reversion-Edge - falsifiziert.**
- Prämisse verfehlt: β = 1.158, Engle-Granger p = 0.33 auf TRAIN (keine Kointegration), OU-t½ 118 Tage.
- Alle Fenster negativ: FULL Sharpe −0.29 / −0.36 / −0.31 (W20 / 60 / 120), TRAIN −0.35 / −0.48 / −0.38; TEST mit
  W* = 20 (bestes, aber negatives TRAIN-Sharpe) Sharpe −0.19, netto −85 923 EUR aus 28 Trades (Trefferquote 54 %),
  DSR 0.1 %; W60 / W120 im TEST −0.08 / −0.00.
- Schon ohne Kosten negativ (0 bps, FULL: −0.71 bis −1.14 Mio. EUR). Damit ist das Ergebnis falsifiziert, nicht bloß
  unterpowert: Jedes Kostenszenario vergrößert den Verlust nur.
- Risiko: MaxDD −1.03 bis −1.56 Mio. EUR bei 1 Mio. EUR Brutto-Nominal (FULL). TTF ist 2021/22 gegenüber EUA
  ausgebrochen und nicht zurückgekehrt; ein 3.8σ-Hard-Stop auf einem rollierenden z schützt nicht vor einem
  Regimewechsel. Positive Jahre sind die Ausnahme (W20: 2019, 2021, 2024, 2025; W60: 2019, 2024; W120: 2026).

**3. Teststärke und Kosten.**
- Martingal-Kurse: 0/20 PASS (alle Familien). Injizierter, handelbarer OU-Edge (t½ 5 Tage, sd 8 %, Median TEST-Sharpe
  1.82): 3/20 PASS. Die DSR-Hürde (N = 14, ≈ 3 Jahre TEST) verlangt ≈ 2.4 Sharpe. Für TTF↔EUA ist das irrelevant, weil
  schon die Punktschätzungen negativ sind.
- Die vorgegebenen Kosten (2 bps, 1.25 EUR/Lot) sind für TTF und EUA in ruhigen Phasen realistisch, für Power-Futures
  (Geld-Brief-Spanne eher 10-60 bps) und für 2022 (TTF 50-150 bps) zu niedrig. Am Urteil ändert das nichts (Tabelle 7).

**4. Konsequenz.**
- Frontier 2 ist in dieser Form verworfen: kein Signal, kein Veto, kein Trial; `data/dsr_trial_log.json` unverändert.
  Keine Nachkalibrierung von W, Schwellen, β-Fenster oder Kosten auf diesem Material - 2018-2026 ist für TTF/EUA/Kohle
  jetzt gesehen.
- Der CSS/CDS-Futures-Test ist nicht falsifiziert, sondern mit den vorhandenen Daten **nicht durchführbar**. Er braucht
  EEX-Phelix-DE-Settlements (Base Month / Quarter / Cal; kostenpflichtig: EEX DataSource, ICE / LSEG, Montel) und
  TTF-Kurse je Kontrakt für echte Rolls. Erst damit ist eine neue, vorab registrierte Hypothese sinnvoll - und wegen
  der gesehenen Fuel-Legs nur als Forward-/Paper-Test.
- Die 27 Varianten × Fenster-Auswertungen und die 6 Kostenstufen dieses Laufs zählen als Vorab-Exploration jeder
  künftigen Registrierung auf TTF/EUA/Kohle/Power-Spreads.
- Verifikation: unabhängige Nachrechnung direkt aus der Parquet-Datei (eigene Spread-, z-, Handels- und Kostenlogik) für
  css_W20/W120, cds_W20 und ttf_eua_W20/W60 (FULL und TEST). Trades, Netto-PnL (centgenau), Sharpe (6 Dezimalen),
  Trefferquote und Power-Leg-PnL sind identisch, ebenso β, Time Stops und TEST-Beginn.
<!-- MANUAL-END -->

## 1. Design (vorab eingefroren)

| Baustein | Festlegung |
|---|---|
| Spreads | CSS = Power − TTF/0.50 − 0.375·EUA · CDS = Power − (API2/6.978)/0.38 − 0.85·EUA (EUR/MWh_el) · TTF↔EUA: s = ln TTF − β·ln EUA, β aus TRAIN-OLS |
| Power-Leg | DE_LU Day-Ahead-Baseload des Liefertags t (publiziert t−1 13:00) - **kein Future, tradeable = False** |
| Signal | z_W = (S − MA_W)/SD_W über W ∈ [20, 60, 120] Handelstage (inkl. t); Einstieg 2.0 ≤ |z| < 3.8: z > 0 → Short Spread (Short Power / Long Gas+EUA), z < 0 → Long |
| Ausstieg | Reversal |z| ≤ 0.5 (richtungsabhängig), Hard Stop |z| ≥ 3.8, Time Stop clip(⌈2.5·t½⌉, 5, 120) Handelstage (t½ = OU-Halbwertszeit auf TRAIN) |
| Ausführung | Signal am Settlement t → Fill am Settlement des nächsten Handelstags; Roll-Fenster-Änderungen (TTF, Kohle) neutralisiert |
| Größe | Brutto-Nominal 1 000 000 EUR je Trade bei Einstieg (css/cds physikalisch  ttf_eua β-neutral); Kapital 1 000 000 EUR |
| Kosten | Spread 2.0 bps Round Trip je Leg (½ je Fill), 1.25 EUR je Lot/Leg/Fill (TTF/Power 730 MWh, EUA/Kohle 1 000 t), FTT 0.0 · Sensitivität [0.0, 2.0, 5.0, 10.0, 25.0] bps |
| Protokoll | Handelstage 2018-01-02 → 2026-09-25; 60/40 chronologisch; Embargo = längste mögliche Haltedauer; W* = bestes TRAIN-Netto-Sharpe (Gleichstand → größeres W) |
| Lesart | FAIL mit TEST-Sharpe ≤ 0 = falsifiziert; FAIL allein am DSR (alles andere erfüllt) = nicht belegt (Teststärke Abschnitt 10); PASS qualifiziert höchstens einen Forward-Paper-Trial |
| Urteil | PASS ⇔ alle Legs handelbar · Prämisse (ttf_eua: EG-p ≤ 0.05, β ≥ 0.05) · TEST Sharpe > 0 · TEST DSR ≥ 95% (N = 14) · TEST netto > 0 bei 10 bps · FULL netto ohne 2022 > 0 |

## 2. Instrumente und Handelbarkeit

| Leg | Reihe | steht für | Lot | handelbar | Roll-Fenster | Einschränkung |
|---|---|---|---|---|---|---|
| ttf | commodity_fetcher['ttf'] = Yahoo TTF=F (NYMEX Dutch TTF month, ICE Endex settlement) | ICE Endex Dutch TTF Gas Month Future (1 MW x hours of the month, ~730 MWh) | 730 MWh | ✅ | f-2, f-1, f+0 | front-month series spliced at expiry: changes in the roll window (last two weekdays of the month and the first weekday of the next) are neutralised; no per-contract history |
| eua | commodity_fetcher['eua'] = SendeCO2 EUA (EUR/t) | ICE Endex EUA Futures, front December (1,000 t) | 1000 t | ✅ | – | the series is the spot price: December future = spot x (1 + r*tau), carry (<= 3.5 % p.a. in 2023-2026) not modelled; no roll gap |
| coal | commodity_fetcher['coal'] = Yahoo MTF=F (USD) at the ECB rate of the day | ICE Rotterdam Coal (API2) Month Future (1,000 t) | 1000 t | ✅ | f-1, f+0, f+1 | monthly averaging contract spliced at the start of the month (window neutralised); USD -> EUR on the level (FX of the notional included); Yahoo stops 2025-12-26 |
| power | entsoe_fetcher DE_LU: SDAC day-ahead baseload of delivery day t (complete CET/CEST days) | EEX Phelix-DE Base Month Future (1 MW x hours, ~730 MWh) - NOT in the data | 730 MWh | ❌ **nein** | – | spot price of a non-storable commodity: each day-ahead price belongs to one delivery day, no position can be carried from day t to t+1 - the change of the proxy is not an attainable PnL (tradeable = False) |

| Leg | Roll-Änderungen | Ø |Δln| Roll | Ø |Δln| sonst | Σ neutralisiert |
|---|---|---|---|---|
| ttf | 311 | 4.13 % | 3.27 % | +112.3 % |
| coal | 277 | 2.86 % | 1.17 % | +57.4 % |

Autokorrelation der Tagesänderungen im Handelsfenster (roll-neutralisiert; Spread = Änderung einer Long-Einheit). Ein handelbarer Future ist nahe einem Martingal (ACF ≈ 0); stark negative ACF bedeutet mechanische Mean-Reversion eines nicht haltbaren Spotpreises.

| Reihe | handelbar | n | ACF1 | ACF2 | ACF3 | ACF4 | ACF5 | ±95 % |
|---|---|---|---|---|---|---|---|---|
| ttf | ✅ | 2175 | 0.091 | −0.085 | −0.048 | 0.171 | −0.093 | 0.042 |
| eua | ✅ | 2175 | −0.026 | 0.067 | 0.004 | −0.003 | −0.076 | 0.042 |
| coal | ✅ | 1992 | −0.109 | 0.079 | −0.078 | −0.031 | 0.151 | 0.044 |
| power | ❌ | 2175 | −0.126 | −0.188 | −0.034 | −0.030 | 0.043 | 0.042 |
| spread:css | ❌ | 2175 | −0.170 | −0.236 | −0.011 | −0.035 | 0.034 | 0.042 |
| spread:cds | ❌ | 1992 | −0.112 | −0.199 | −0.035 | −0.039 | 0.056 | 0.044 |
| spread:ttf_eua | ✅ | 2175 | 0.071 | −0.019 | −0.003 | 0.077 | −0.031 | 0.042 |

## 3. TRAIN-Parameter und Fenster

TRAIN 2018-01-02 → 2023-03-28 · Embargo 121 Handelstage · TEST 2023-09-25 → 2026-09-25 (CDS bis zum letzten Kohlekurs) · 2175 Handelstage im Fenster.

| Familie | Legs | β | EG-p (TRAIN) | t½ (Tage) | Time Stop | Datenende | W* |
|---|---|---|---|---|---|---|---|
| css | power / ttf / eua | – | – | 2.4 | 6 | 2026-09-25 | 120 |
| cds | power / coal / eua | – | – | 6.6 | 17 | 2025-12-31 | 120 |
| ttf_eua | ttf / eua | 1.158 | 0.330 | 118.0 | 120 | 2026-09-25 | 20 |

## 4. Urteil je Familie (vorab registriert)

| Familie | W* | handelbar | Prämisse | TEST Sharpe | TEST DSR | TEST netto @ 10 bps (EUR) | FULL netto ohne 2022 | Urteil | verfehlt |
|---|---|---|---|---|---|---|---|---|---|
| css | W120 | ❌ | ✅ | 1.73 ✅ | 55.6 % ❌ | +5 264 478 ✅ | +12 776 859 ✅ | ❌ FAIL | tradeable, oos_dsr |
| cds | W120 | ❌ | ✅ | 1.56 ✅ | 43.7 % ❌ | +3 213 493 ✅ | +14 019 490 ✅ | ❌ FAIL | tradeable, oos_dsr |
| ttf_eua | W20 | ✅ | ❌ | −0.19 ❌ | 0.1 % ❌ | −108 290 ❌ | −287 392 ❌ | ❌ FAIL | premise, oos_sharpe_positive, oos_dsr, oos_stress_positive, ex_crisis_positive |

## 5. Alle Varianten × Fenster (Primärkosten)

| Variante | Fenster | Zeitraum | Trades | Win | Brutto EUR | Netto EUR | Sharpe brutto | Sharpe netto | PSR | DSR | MaxDD EUR | Break-even bps | Ø Tage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| css_W20 | full | 2018-01-02 → 2026-09-25 | 105 | 73 % | +15 402 156 | +15 371 335 | 1.66 | 1.65 | 100.0 % | 36.5 % | −928 087 | 1 418.4 | 2.5 |
| css_W20 | train | 2018-01-02 → 2023-03-28 | 59 | 76 % | +9 660 553 | +9 641 857 | 1.78 | 1.78 | 100.0 % | 43.2 % | −653 759 | 1 565.5 | 2.6 |
| css_W20 | test | 2023-09-25 → 2026-09-25 | 41 | 68 % | +4 599 011 | +4 588 387 | 1.46 | 1.46 | 99.7 % | 35.5 % | −928 087 | 1 115.1 | 2.5 |
| css_W60 | full | 2018-01-02 → 2026-09-25 | 90 | 71 % | +11 015 491 | +10 989 749 | 1.49 | 1.49 | 100.0 % | 18.3 % | −597 320 | 1 208.3 | 2.6 |
| css_W60 | train | 2018-01-02 → 2023-03-28 | 50 | 72 % | +6 768 436 | +6 753 100 | 1.52 | 1.52 | 100.0 % | 18.5 % | −597 320 | 1 332.5 | 2.8 |
| css_W60 | test | 2023-09-25 → 2026-09-25 | 35 | 71 % | +4 137 475 | +4 128 383 | 1.64 | 1.64 | 99.9 % | 48.2 % | −426 267 | 1 172.7 | 2.4 |
| css_W120 | full | 2018-01-02 → 2026-09-25 | 104 | 77 % | +14 672 746 | +14 642 911 | 1.76 | 1.75 | 100.0 % | 50.4 % | −906 678 | 1 386.9 | 2.7 |
| css_W120 | train | 2018-01-02 → 2023-03-28 | 59 | 78 % | +8 497 841 | +8 479 774 | 1.81 | 1.81 | 100.0 % | 46.4 % | −906 678 | 1 421.9 | 2.7 |
| css_W120 | test | 2023-09-25 → 2026-09-25 | 40 | 75 % | +5 307 348 | +5 296 988 | 1.74 | 1.73 | 99.9 % | 55.6 % | −456 908 | 1 305.5 | 2.6 |
| cds_W20 | full | 2018-01-02 → 2025-12-31 | 90 | 82 % | +15 681 889 | +15 658 811 | 1.79 | 1.79 | 100.0 % | 55.5 % | −733 364 | 1 709.6 | 2.8 |
| cds_W20 | train | 2018-01-02 → 2023-03-28 | 58 | 79 % | +9 508 843 | +9 493 371 | 1.65 | 1.65 | 100.0 % | 29.0 % | −733 364 | 1 598.9 | 3.1 |
| cds_W20 | test | 2023-09-25 → 2025-12-31 | 26 | 88 % | +4 930 224 | +4 924 133 | 2.15 | 2.15 | 100.0 % | 81.3 % | −487 966 | 1 910.6 | 2.4 |
| cds_W60 | full | 2018-01-02 → 2025-12-31 | 86 | 80 % | +13 718 948 | +13 696 928 | 1.66 | 1.66 | 100.0 % | 37.8 % | −1 029 510 | 1 565.0 | 3.3 |
| cds_W60 | train | 2018-01-02 → 2023-03-28 | 56 | 80 % | +9 049 503 | +9 034 695 | 1.58 | 1.58 | 100.0 % | 22.7 % | −835 108 | 1 586.3 | 3.6 |
| cds_W60 | test | 2023-09-25 → 2025-12-31 | 24 | 79 % | +4 267 584 | +4 261 766 | 2.06 | 2.05 | 100.0 % | 76.2 % | −429 842 | 1 734.8 | 2.7 |
| cds_W120 | full | 2018-01-02 → 2025-12-31 | 94 | 77 % | +15 594 228 | +15 570 159 | 1.80 | 1.79 | 100.0 % | 55.6 % | −760 679 | 1 634.3 | 3.2 |
| cds_W120 | train | 2018-01-02 → 2023-03-28 | 64 | 81 % | +11 138 933 | +11 121 920 | 1.86 | 1.86 | 100.0 % | 52.9 % | −760 679 | 1 705.1 | 3.4 |
| cds_W120 | test | 2023-09-25 → 2025-12-31 | 25 | 64 % | +3 239 353 | +3 233 491 | 1.56 | 1.56 | 99.4 % | 43.7 % | −487 966 | 1 295.5 | 2.8 |
| ttf_eua_W20 | full | 2018-01-02 → 2026-09-25 | 74 | 51 % | −706 836 | −729 385 | −0.28 | −0.29 | 20.3 % | 0.0 % | −1 031 569 | −96.2 | 12.9 |
| ttf_eua_W20 | train | 2018-01-02 → 2023-03-28 | 42 | 50 % | −612 071 | −626 284 | −0.34 | −0.35 | 21.7 % | 0.0 % | −847 146 | −145.8 | 14.9 |
| ttf_eua_W20 | test | 2023-09-25 → 2026-09-25 | 28 | 54 % | −78 638 | −85 923 | −0.17 | −0.19 | 37.5 % | 0.1 % | −315 447 | −28.7 | 10.1 |
| ttf_eua_W60 | full | 2018-01-02 → 2026-09-25 | 40 | 57 % | −1 135 471 | −1 147 750 | −0.35 | −0.36 | 14.9 % | 0.0 % | −1 562 725 | −278.5 | 32.6 |
| ttf_eua_W60 | train | 2018-01-02 → 2023-03-28 | 21 | 48 % | −1 105 987 | −1 113 258 | −0.48 | −0.48 | 14.0 % | 0.0 % | −1 562 725 | −510.7 | 41.4 |
| ttf_eua_W60 | test | 2023-09-25 → 2026-09-25 | 17 | 65 % | −45 735 | −50 210 | −0.07 | −0.08 | 44.5 % | 0.1 % | −403 589 | −27.3 | 23.3 |
| ttf_eua_W120 | full | 2018-01-02 → 2026-09-25 | 21 | 43 % | −787 069 | −793 376 | −0.31 | −0.31 | 18.0 % | 0.0 % | −1 152 697 | −368.8 | 50.3 |
| ttf_eua_W120 | train | 2018-01-02 → 2023-03-28 | 13 | 38 % | −697 795 | −702 068 | −0.37 | −0.38 | 19.3 % | 0.0 % | −1 083 848 | −520.8 | 49.8 |
| ttf_eua_W120 | test | 2023-09-25 → 2026-09-25 | 8 | 50 % | +969 | −1 067 | 0.00 | −0.00 | 49.9 % | 0.2 % | −329 878 | 0.7 | 44.4 |

## 6. Leg-Zerlegung des Brutto-PnL (FULL)

| Variante | Brutto | ttf | eua | coal | power | handelbare Legs | nicht handelbar (Power) |
|---|---|---|---|---|---|---|---|
| css_W20 | +15 402 156 | −71 640 | +54 823 | – | +15 418 973 | −16 817 | +15 418 973 |
| css_W60 | +11 015 491 | −327 458 | −21 766 | – | +11 364 715 | −349 224 | +11 364 715 |
| css_W120 | +14 672 746 | +292 013 | +59 717 | – | +14 321 016 | +351 730 | +14 321 016 |
| cds_W20 | +15 681 889 | – | +133 842 | +25 550 | +15 522 498 | +159 391 | +15 522 498 |
| cds_W60 | +13 718 948 | – | −50 559 | −70 835 | +13 840 342 | −121 394 | +13 840 342 |
| cds_W120 | +15 594 228 | – | +76 466 | −58 569 | +15 576 331 | +17 897 | +15 576 331 |
| ttf_eua_W20 | −706 836 | −131 125 | −575 711 | – | – | −706 836 | +0 |
| ttf_eua_W60 | −1 135 471 | −432 637 | −702 834 | – | – | −1 135 471 | +0 |
| ttf_eua_W120 | −787 069 | −1 096 058 | +308 989 | – | – | −787 069 | +0 |

## 7. Kostensensitivität (Netto-PnL EUR / Sharpe)

| Variante | Fenster | 0 bps | 2 bps | 5 bps | 10 bps | 25 bps |
|---|---|---|---|---|---|---|
| css_W20 | full | +15 393 040 / 1.65 | +15 371 335 / 1.65 | +15 338 777 / 1.65 | +15 284 514 / 1.64 | +15 121 724 / 1.62 |
| css_W20 | test | +4 596 631 / 1.46 | +4 588 387 / 1.46 | +4 576 021 / 1.46 | +4 555 410 / 1.45 | +4 493 578 / 1.43 |
| css_W60 | full | +11 007 969 / 1.49 | +10 989 749 / 1.49 | +10 962 419 / 1.48 | +10 916 868 / 1.48 | +10 780 216 / 1.46 |
| css_W60 | test | +4 135 436 / 1.64 | +4 128 383 / 1.64 | +4 117 804 / 1.63 | +4 100 172 / 1.62 | +4 047 277 / 1.60 |
| css_W120 | full | +14 664 057 / 1.76 | +14 642 911 / 1.75 | +14 611 192 / 1.75 | +14 558 327 / 1.74 | +14 399 732 / 1.73 |
| css_W120 | test | +5 305 115 / 1.74 | +5 296 988 / 1.73 | +5 284 797 / 1.73 | +5 264 478 / 1.72 | +5 203 522 / 1.70 |
| cds_W20 | full | +15 677 151 / 1.79 | +15 658 811 / 1.79 | +15 631 301 / 1.79 | +15 585 450 / 1.78 | +15 447 898 / 1.77 |
| cds_W20 | test | +4 929 293 / 2.15 | +4 924 133 / 2.15 | +4 916 394 / 2.15 | +4 903 494 / 2.14 | +4 864 795 / 2.12 |
| cds_W60 | full | +13 714 455 / 1.66 | +13 696 928 / 1.66 | +13 670 639 / 1.66 | +13 626 823 / 1.65 | +13 495 377 / 1.64 |
| cds_W60 | test | +4 266 685 / 2.06 | +4 261 766 / 2.05 | +4 254 388 / 2.05 | +4 242 090 / 2.04 | +4 205 197 / 2.02 |
| cds_W120 | full | +15 589 237 / 1.80 | +15 570 159 / 1.79 | +15 541 542 / 1.79 | +15 493 848 / 1.78 | +15 350 764 / 1.77 |
| cds_W120 | test | +3 238 491 / 1.56 | +3 233 491 / 1.56 | +3 225 992 / 1.56 | +3 213 493 / 1.55 | +3 175 997 / 1.53 |
| ttf_eua_W20 | full | −714 526 / −0.28 | −729 385 / −0.29 | −751 673 / −0.29 | −788 819 / −0.31 | −900 259 / −0.35 |
| ttf_eua_W20 | test | −80 331 / −0.17 | −85 923 / −0.19 | −94 310 / −0.20 | −108 290 / −0.23 | −150 229 / −0.32 |
| ttf_eua_W60 | full | −1 139 567 / −0.35 | −1 147 750 / −0.36 | −1 160 026 / −0.36 | −1 180 486 / −0.37 | −1 241 864 / −0.39 |
| ttf_eua_W60 | test | −46 782 / −0.07 | −50 210 / −0.08 | −55 352 / −0.09 | −63 921 / −0.10 | −89 629 / −0.14 |
| ttf_eua_W120 | full | −789 097 / −0.31 | −793 376 / −0.31 | −799 796 / −0.31 | −810 495 / −0.31 | −842 592 / −0.33 |
| ttf_eua_W120 | test | +528 / 0.00 | −1 067 / −0.00 | −3 461 / −0.01 | −7 449 / −0.01 | −19 415 / −0.04 |

## 8. Netto-PnL je Kalenderjahr (FULL, EUR)

| Variante | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| css_W20 | +1 541 548 | +576 721 | +2 929 425 | +2 602 699 | +1 555 560 | +1 583 120 | +2 676 108 | +2 390 474 | −484 320 |
| css_W60 | +766 388 | +436 745 | +2 232 122 | +1 753 667 | +1 564 178 | +217 032 | +820 609 | +2 576 963 | +622 045 |
| css_W120 | +1 184 953 | +772 880 | +2 679 150 | +1 976 740 | +1 866 052 | +1 090 857 | +1 865 238 | +2 316 547 | +890 495 |
| cds_W20 | +1 946 040 | +497 603 | +1 980 826 | +2 106 990 | +2 177 216 | +2 046 720 | +2 732 956 | +2 170 459 | – |
| cds_W60 | +2 146 902 | +601 208 | +1 384 217 | +3 498 013 | +1 404 356 | +557 503 | +1 453 878 | +2 650 853 | – |
| cds_W120 | +1 256 897 | +956 122 | +2 182 931 | +3 997 200 | +1 550 670 | +2 590 168 | +1 567 198 | +1 468 974 | – |
| ttf_eua_W20 | −41 272 | +96 246 | −151 166 | +88 368 | −441 993 | −338 570 | +142 993 | +14 064 | −98 056 |
| ttf_eua_W60 | −130 544 | +11 661 | −359 229 | −390 824 | −73 030 | −289 448 | +161 767 | −32 510 | −45 595 |
| ttf_eua_W120 | −72 751 | −140 434 | −163 361 | −64 688 | −71 497 | −337 370 | −116 810 | −10 919 | +184 455 |

## 9. Exit-Gründe (FULL)

| Variante | reversal | hard_stop | time_stop | window_end |
|---|---|---|---|---|
| css_W20 | 103 | 0 | 2 | 0 |
| css_W60 | 84 | 5 | 1 | 0 |
| css_W120 | 92 | 6 | 6 | 0 |
| cds_W20 | 89 | 0 | 1 | 0 |
| cds_W60 | 79 | 5 | 2 | 0 |
| cds_W120 | 86 | 7 | 1 | 0 |
| ttf_eua_W20 | 74 | 0 | 0 | 0 |
| ttf_eua_W60 | 39 | 1 | 0 | 0 |
| ttf_eua_W120 | 17 | 2 | 1 | 1 |

## 10. Teststärke (synthetisch, echter Kalender, eingefrorene Regel)

Je 20 Seeds: Martingal-Kurse (kein Edge) und ein injizierter, handelbarer TTF↔EUA-Edge (TTF = EUA · exp(0.3 + OU), t½ = 5 Tage, sd = 8%). Kein echter Kurs beteiligt.

| Art | Familie | Läufe | PASS-Quote | PASS ohne Handelbarkeit | Median TEST-Sharpe | Median TEST-DSR |
|---|---|---|---|---|---|---|
| injected_ou | cds | 20 | 0 % | 0 % | 0.26 | 2.7 % |
| injected_ou | css | 20 | 0 % | 0 % | 0.83 | 12.8 % |
| injected_ou | ttf_eua | 20 | 15 % | 15 % | 1.82 | 78.2 % |
| martingale | cds | 20 | 0 % | 0 % | 0.26 | 8.8 % |
| martingale | css | 20 | 0 % | 0 % | 0.15 | 7.0 % |
| martingale | ttf_eua | 20 | 0 % | 0 % | 0.00 | 4.1 % |

## 11. Reproduktion

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.futures_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_futures_fetcher.py tests/test_commodity_futures_engine.py
```
