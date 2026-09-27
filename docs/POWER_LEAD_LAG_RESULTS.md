# Power Lead-Lag & Event Study: Day-Ahead-Preise → EUR-Versorger

Erzeugt 2026-09-27T14:51:10+00:00 von `src/analysis/power_lead_lag_analysis.py` · Code-Commit `e52f40ab87` · Spezifikation `v1-2026-09-27` (SHA-256 `bfe26bddfadb1e8c`) · Aktien-Snapshot `2026-09-27` (Fingerprint `581badda1f33`) · 10 ENTSO-E-Zonen (SHA-256 je Datei in der JSON).

**Explorative Messung, kein DSR-Trial:** keine Handelsregel, kein Sharpe, keine Parametersuche; die Spezifikation wurde vor dem ersten Lauf auf echten Daten committet (blind). `data/dsr_trial_log.json` unverändert. Tabellen und Zahlen sind generiert (`data/fundamental/lead_lag_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (27.09.2026, von Hand)

**Kurzfassung: kein belastbarer Lead-Lag.** Die Day-Ahead-Auktion (publiziert 13:00) führt die Tagesrenditen der 25
EUR-Versorger weder am selben Tag noch an T+1…T+3 in einer Form, die die Korrektur für multiples Testen überlebt oder
nach Kosten handelbar wäre. Lauf auf Code-Commit `e52f40a` (vorab gepusht), Spezifikation unverändert (`bfe26bdd…`),
3 242 Handelstage 2014-2026, 2 565 Signaltage, 1 381 entclusterte Zonen-Ereignisse (704 Spikes, 677 Drops; 338 in
2015-2019, 1 043 in 2020-2026), 3 062 Titel-Ereignisse.

**1. Kreuzkorrelation (x_T = B(T⁺)/MA20 − 1).**
- Einzeltitel: **0 von 500 Tests BH-signifikant** (q = 5 %, kleinstes korrigiertes p 0.21); nominal p < 0.05: 8 / 19 /
  11 / 12 je Familie bei 6.25 erwarteten Zufallstreffern. Größter Betrag: |r| = 0.087 (Fortum, d_T relativ, Lag 1), für
  x_T 0.068 (IG.MI, Lag 0) → R² < 1 %.
- Gepoolt, Rohrenditen, **T+1 / T+2 / T+3**: Erzeuger −0.004 (t −0.34) / +0.010 (t 0.86) / −0.003 (t −0.32); Netze
  −0.015 (t −1.15) / −0.009 (t −0.66) / −0.014 (t −1.11); alle −0.007 / +0.003 / −0.008 (|t| < 0.8). Kein Lag 1-3 ist
  roh signifikant; relativ nur Netze Lag 2 −0.025 (t −2.27, p 0.023, nicht korrigiert, 1 von 240 gepoolten Tests).
- Nominal signifikant ist nur **Lag 0** mit **negativem** Vorzeichen: Netze −0.036 (t −2.50), alle relativ −0.015
  (t −2.68). Das **Placebo Lag −1** (Rendite vollständig vor der Auktion) ist gleich groß: alle relativ −0.012
  (t −2.34), Netze roh −0.019 (t −1.45). Der Zusammenhang besteht also schon vor der Veröffentlichung - ein gemeinsamer
  Faktor (Gas-/Terminmarkt, Regulierungsrisiko), kein Informationsvorsprung der Auktion.
- Signal d_T (Tagesveränderung): gleiches Bild, 0 BH-Treffer, gepoolt nur Netze Lag 2 nominal (t −1.98 / −2.47).

**2. Event-Study (|x_T| ≥ 30 %, CAR [−1,+5], Marktmodell gegen Leave-Region-out-Sleeve).**

| | Erzeuger | Netze | alle |
|---|---|---|---|
| Spike > +30 %, CAR [−1,+5] | +0.27 % (t 1.72, 365 Daten) | −0.29 % (t −1.59, 199) | +0.19 % (t 1.42, 392) |
| Drop < −30 %, CAR [−1,+5] | −0.14 % (t −0.69, 357) | +0.04 % (t 0.14, 160) | −0.11 % (t −0.57, 371) |
| Spike, Tag 0 / Drift [+1,+5] | −0.00 % / +0.14 % | −0.07 % / −0.17 % | −0.01 % / +0.12 % |
| Drop, Tag 0 / Drift [+1,+5] | +0.01 % / −0.12 % | +0.00 % / +0.01 % | +0.02 % / −0.09 % |

- **0 von 40 Gruppentests BH-signifikant** (kleinstes korrigiertes p 0.29). Am Tag 0 - dem Tag, an dem die Auktion
  publiziert wird - ist die Reaktion null (|CAAR| ≤ 0.07 %). Die einzigen nominal signifikanten Gruppenwerte liegen
  **vor** dem Ereignis (Tag −1: Erzeuger-Spikes +0.12 %, t 2.01; E.ON-Spikes −0.33 %, t −2.75) → Antizipation.
- Constant-Mean-Modell (absolut) und die Schwellen ±20 % / ±50 % ändern nichts: alle Gruppen-CAR [−1,+5] |t| < 1.8,
  Vorzeichen bei Netzen kippt zwischen den Schwellen.

**3. Erzeuger vs. regulierte Netze.**
- Die Richtung entspricht bei Spikes der Ökonomie (Erzeuger +, Netze −), der Abstand ist aber klein und instabil:
  Kontrast innerhalb derselben Zone und desselben Ereignisses (ES, IT_NORD, PT; 182 Zonen-Ereignisse) Spike [−1,+5]
  **+0.53 % (t 2.05, p 0.042)**, handelbarer Teil [+1,+5] +0.37 % (p 0.107); bei Drops +0.33 % (p 0.21) - **falsches
  Vorzeichen** (Erzeuger müssten bei Preiseinbrüchen zurückfallen). Ein nominales p = 0.04 unter 1 076 Tests ist kein Befund.
- Titel (CAR [−1,+5] Spike / Drop): RWE −0.10 % (t −0.21) / −0.43 % (t −1.06); EDP +0.55 % (1.54) / +0.10 % (0.30);
  Fortum +0.94 % (2.73) / −0.49 % (−1.04) vs. RED −0.03 % (−0.13) / −0.24 % (−0.82); TRN −0.44 % (−1.10) / +0.08 % (0.11);
  REN +0.01 % (0.04) / +0.15 % (0.51). Korrelation Lag 0 (roh): RWE −0.013, EDP −0.019, Fortum +0.004 vs. RED −0.027,
  TRN −0.026, REN −0.028 - alle nicht signifikant. (RWE/EDP/Fortum sind integrierte Erzeuger, keine reinen IPPs.)
- Auffälligste Teilgruppe: **Erneuerbare** (EDPR, ERG, SLR) am Spike-Tag +0.48 % (t 2.75, p 0.007, 106 Daten) - ökonomisch
  plausibel (Merchant-Erzeugung ohne Brennstoffkosten), aber nicht BH-fest und nur Tag 0. Allenfalls Kandidat für eine
  eigene, vorab registrierte Hypothese mit Forward-Test - kein Ergebnis dieser Studie.

**4. Periode 1 (2015-2019) vs. Periode 2 (2020-2026).**
- **2015-2019: nichts.** Gepoolt alle |t| < 1.9 (einzige Ausnahme E.ON relativ Lag 0 +0.066, t 2.06 - ein Titel),
  Event-Study alle |t| < 1.2 (Spikes alle +0.20 %, Drops −0.08 %).
- **2020-2026:** ein negativer Gleichlauf taucht auf - relativ „alle" Lag −1 −0.019 (t −2.88), Lag 0 −0.019 (t −2.70),
  Lag 2 −0.014 (t −2.07), Lag 3 −0.015 (t −2.12); Spike-CAR Erzeuger +0.33 % (t 1.78) vs. Netze −0.38 % (t −1.79). Das
  Placebo ist so stark wie Lag 0 → Regime der Gas-/Preiskrise (Übergewinnsteuern, Preisdeckel, Zinsen), kein Lead-Lag.
  Dreimal so viele Ereignisse wie 2015-2019, trotzdem keine Tag-0-Reaktion. 2020-2026 ist für den EUR-Sleeve zudem
  verbraucht (§4d).

**5. Konsequenz.**
- Execution Reality: eine Paar-Rundreise kostet ≈ 60-80 bps Spread (2 Beine × 30-40 bps) + Kommissionen + ES/IT-FTT.
  Selbst die größten Punktschätzungen (Kontrast-Drift [+1,+5] +0.37 %, Erneuerbare Tag 0 +0.48 % - ab 13:00 nur bis
  zum Schluss handelbar) liegen darunter; sie sind zudem nicht signifikant.
- Die Hypothese „der Day-Ahead-Preis führt Versorgerkurse um 1-3 Handelstage" ist auf Tagesbasis **verworfen**
  (explorativ, kein DSR-Trial; `data/dsr_trial_log.json` unverändert). Keine Änderung an Signalen oder Vetos. Für ein
  CSS-/Strompreis-Veto folgt: ein Informationsvorsprung gegenüber Aktien auf Tagesbasis ist nicht belegt - ein Veto
  bräuchte eine Regime-Begründung (Niveau/Volatilität), keine Lead-Lag-Begründung.
- Die 1 076 hier gerechneten Tests zählen als Vorab-Exploration, falls aus diesem Material je ein Trial (N ≥ 6)
  registriert wird.
- Verifikation: unabhängige Nachrechnung mit eigenem Code direkt aus den Parquet-Dateien - 18 Korrelationen (RWE, ENGIE,
  IG, Fortum, RED, SRG × Lag 0-2) und die Fortum-Event-Study (107 Spikes / 130 Drops, CAAR +0.941 % / −0.492 %) stimmen
  auf die fünfte Nachkommastelle.
<!-- MANUAL-END -->

## 1. Design (vorab eingefroren)

| Baustein | Festlegung |
|---|---|
| Handelsraster | EUR-Sleeve-Kalender (≥ 50% der 25 Titel mit Kurs), 3242 Tage 2014-01-02 → 2026-09-25 |
| Signaltag T | Handelstag, dessen nächster Handelstag T⁺ der nächste Kalendertag ist; Preis für T⁺ publiziert T 13:00 CET/CEST < Schluss T 17:30 CET/CEST (je Zeile geprüft). Freitage/Vorfeiertage: Preis des nächsten Handelstags erst am Wochenende/Feiertag → kein Signal |
| Baseload B(D) | Mittel aller Stunden des CET/CEST-Liefertags, nur vollständige Tage |
| Signal x_T (primär) | B(T⁺)/MA20(T⁺) − 1; MA über die 20 Handelstage vor T⁺ (alle vor T 13:00 publiziert), MA ≥ 5 EUR/MWh |
| Signal d_T (sekundär) | B(T⁺)/B(T) − 1 (B(T) ≥ 5 EUR/MWh) |
| Renditen | einfache Total-Return-Renditen (adjustierter Schluss) auf dem Raster; Lag k = Rendite des k-ten Handelstags nach T; k = 0 enthält die Publikation, k = −1 = Placebo |
| Relative Rendite | Rendite − gleichgewichteter Sleeve ohne die eigene Strom-Region (DE_LU+AT, ES+PT, IT-Zonen, FR, BE, FI) |
| Kreuzkorrelation | Pearson, Spearman, HAC-t (Newey-West 5 Lags); BH q = 5% je Familie Signal × Renditetyp (25 × 5 Tests); gepoolt: Driscoll-Kraay je Firmentyp |
| Ereignis | |x_T| ≥ 30%, je Zone entclustert (≥ 7 Handelstage Abstand); Tag 0 = T; Sensitivität 20%, 50% |
| Abnormale Rendite | Marktmodell (primär) gegen den Leave-Region-out-Benchmark, Schätzfenster [-260, -11] (≥ 120 Beob.); Constant-Mean-Modell (absolut) sekundär |
| Inferenz CAR | Mittel je Ereignisdatum, t-Test + Wilcoxon über Daten (Cluster = Datum) |
| Firmentypen | aus `power_zone_mapping` (vor Datenkontakt): Erzeuger = integriert + erneuerbar (17), Netze = Strom-/Gas-ÜNB/-Verteilnetz (7), grid_retail = E.ON (1) |

## 2. Signal je Zone (x_T = Abweichung vom 20-Tage-Mittel)

| Zone | Signaltage | mit x_T | ab | Median | P5 / P95 | P1 / P99 | Tage ≥ +30 % | Tage ≤ −30 % | Events Spike | Events Drop |
|---|---|---|---|---|---|---|---|---|---|---|
| AT | 2565 | 2352 | 2015-02-02 | +1.4 % | −32.2 % / +37.9 % | −52.1 % / +65.3 % | 187 | 144 | 69 | 72 |
| BE | 2565 | 2352 | 2015-02-02 | +0.1 % | −37.0 % / +46.1 % | −62.6 % / +74.5 % | 261 | 173 | 89 | 75 |
| DE_LU | 2565 | 2352 | 2015-02-02 | +2.6 % | −40.7 % / +43.6 % | −65.8 % / +76.5 % | 246 | 219 | 87 | 102 |
| ES | 2565 | 2362 | 2015-01-14 | +2.0 % | −48.6 % / +44.9 % | −87.7 % / +120.7 % | 243 | 220 | 70 | 74 |
| FI | 2565 | 2359 | 2015-01-20 | −2.2 % | −82.4 % / +102.9 % | −97.9 % / +271.4 % | 420 | 486 | 108 | 130 |
| FR | 2565 | 2352 | 2015-02-02 | +1.3 % | −46.6 % / +54.6 % | −76.9 % / +109.3 % | 309 | 241 | 94 | 89 |
| IT_CSUD | 2565 | 2352 | 2015-02-02 | +0.3 % | −22.3 % / +26.6 % | −34.2 % / +49.5 % | 87 | 39 | 38 | 16 |
| IT_NORD | 2565 | 2352 | 2015-02-02 | +0.4 % | −21.6 % / +30.1 % | −37.0 % / +50.7 % | 121 | 47 | 46 | 15 |
| IT_SUD | 2565 | 2352 | 2015-02-02 | +1.0 % | −23.7 % / +25.5 % | −37.1 % / +49.8 % | 86 | 61 | 37 | 32 |
| PT | 2565 | 2347 | 2015-01-13 | +1.9 % | −48.5 % / +44.6 % | −88.5 % / +120.7 % | 237 | 219 | 66 | 72 |

Signaltage = 2565 von 3242 Handelstagen (79%); Events nach Entclusterung.

## 3. Kreuzkorrelation

### 3.1 Gepoolt je Firmentyp - Signal x_T (Abweichung vom MA20)

Zelle: gepoolte Korrelation (Driscoll-Kraay-t); * p < 0.05, ** < 0.01, *** < 0.001.

| Rendite | Gruppe | Titel | Beob. | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | generators | 17 | 39898 | −0.012 (−1.04) | −0.018 (−1.51) | −0.004 (−0.34) | 0.010 (0.86) | −0.003 (−0.32) |
| raw | networks | 7 | 16082 | −0.019 (−1.45) | −0.036 (−2.50*) | −0.015 (−1.15) | −0.009 (−0.66) | −0.014 (−1.11) |
| raw | grid_retail | 1 | 2348 | −0.033 (−1.24) | −0.001 (−0.03) | 0.006 (0.26) | −0.036 (−1.81) | −0.041 (−1.70) |
| raw | all | 25 | 58328 | −0.015 (−1.32) | −0.022 (−1.87) | −0.007 (−0.60) | 0.003 (0.25) | −0.008 (−0.75) |
| relative | generators | 17 | 39898 | −0.011 (−1.87) | −0.011 (−1.86) | −0.002 (−0.37) | 0.001 (0.25) | −0.005 (−0.98) |
| relative | networks | 7 | 16082 | −0.012 (−1.06) | −0.026 (−2.26*) | −0.014 (−1.20) | −0.025 (−2.27*) | −0.018 (−1.72) |
| relative | grid_retail | 1 | 2348 | −0.025 (−0.87) | 0.002 (0.09) | 0.018 (0.74) | −0.030 (−1.42) | −0.043 (−1.52) |
| relative | all | 25 | 58328 | −0.012 (−2.34*) | −0.015 (−2.68**) | −0.004 (−0.87) | −0.007 (−1.37) | −0.010 (−1.90) |

### 3.2 Gepoolt - Signal d_T (Tagesveränderung B(T⁺)/B(T) − 1)

| Rendite | Gruppe | Titel | Beob. | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | generators | 17 | 39948 | −0.009 (−0.98) | −0.008 (−0.71) | 0.008 (0.86) | −0.002 (−0.24) | 0.011 (1.29) |
| raw | networks | 7 | 16118 | −0.000 (−0.01) | −0.013 (−0.98) | 0.009 (0.69) | −0.026 (−1.98*) | 0.001 (0.08) |
| raw | grid_retail | 1 | 2361 | −0.023 (−1.21) | 0.009 (0.52) | 0.006 (0.32) | −0.003 (−0.14) | −0.025 (−1.54) |
| raw | all | 25 | 58427 | −0.007 (−0.81) | −0.009 (−0.80) | 0.008 (0.87) | −0.009 (−0.96) | 0.007 (0.80) |
| relative | generators | 17 | 39948 | −0.007 (−0.97) | −0.002 (−0.35) | −0.007 (−0.99) | −0.003 (−0.39) | 0.006 (0.98) |
| relative | networks | 7 | 16118 | 0.007 (0.47) | −0.005 (−0.41) | −0.013 (−0.99) | −0.031 (−2.47*) | −0.006 (−0.56) |
| relative | grid_retail | 1 | 2361 | −0.000 (−0.00) | −0.001 (−0.09) | −0.003 (−0.15) | 0.003 (0.15) | −0.028 (−1.73) |
| relative | all | 25 | 58427 | −0.003 (−0.38) | −0.003 (−0.46) | −0.009 (−1.15) | −0.010 (−1.61) | 0.001 (0.22) |

### 3.3 Teilperiode 2015-2019 - Signal x_T

| Rendite | Gruppe | Titel | Beob. | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | generators | 17 | 16806 | 0.010 (0.66) | −0.001 (−0.04) | −0.015 (−0.89) | −0.006 (−0.35) | −0.005 (−0.30) |
| raw | networks | 7 | 6565 | 0.001 (0.03) | −0.012 (−0.60) | −0.034 (−1.61) | −0.030 (−1.47) | −0.012 (−0.64) |
| raw | grid_retail | 1 | 987 | 0.032 (1.22) | 0.051 (1.67) | 0.039 (1.20) | 0.002 (0.06) | −0.022 (−0.74) |
| raw | all | 25 | 24357 | 0.009 (0.56) | −0.002 (−0.10) | −0.018 (−1.07) | −0.012 (−0.74) | −0.008 (−0.47) |
| relative | generators | 17 | 16806 | −0.001 (−0.06) | −0.007 (−0.80) | −0.005 (−0.57) | 0.007 (0.69) | 0.003 (0.28) |
| relative | networks | 7 | 6565 | −0.005 (−0.34) | −0.030 (−1.83) | −0.022 (−1.42) | −0.015 (−0.93) | −0.006 (−0.33) |
| relative | grid_retail | 1 | 987 | 0.042 (1.44) | 0.066 (2.06*) | 0.062 (1.88) | 0.024 (0.75) | 0.004 (0.13) |
| relative | all | 25 | 24357 | −0.000 (−0.02) | −0.011 (−1.16) | −0.007 (−0.80) | 0.001 (0.15) | 0.000 (0.04) |

### 3.3 Teilperiode 2020-2026 - Signal x_T

| Rendite | Gruppe | Titel | Beob. | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | generators | 17 | 23092 | −0.019 (−1.20) | −0.026 (−1.58) | 0.002 (0.10) | 0.011 (0.70) | −0.005 (−0.37) |
| raw | networks | 7 | 9518 | −0.026 (−1.56) | −0.045 (−2.31*) | −0.009 (−0.54) | −0.007 (−0.40) | −0.016 (−0.91) |
| raw | grid_retail | 1 | 1361 | −0.076 (−1.83) | −0.030 (−0.78) | −0.012 (−0.33) | −0.060 (−2.13*) | −0.055 (−1.53) |
| raw | all | 25 | 33971 | −0.024 (−1.53) | −0.032 (−1.91) | −0.002 (−0.13) | 0.003 (0.20) | −0.010 (−0.70) |
| relative | generators | 17 | 23092 | −0.016 (−1.99*) | −0.015 (−1.87) | −0.000 (−0.03) | −0.003 (−0.46) | −0.010 (−1.32) |
| relative | networks | 7 | 9518 | −0.021 (−1.43) | −0.028 (−1.82) | −0.015 (−0.97) | −0.031 (−2.21*) | −0.021 (−1.61) |
| relative | grid_retail | 1 | 1361 | −0.070 (−1.53) | −0.035 (−0.86) | −0.007 (−0.22) | −0.065 (−2.20*) | −0.073 (−1.72) |
| relative | all | 25 | 33971 | −0.019 (−2.88**) | −0.019 (−2.70**) | −0.005 (−0.68) | −0.014 (−2.07*) | −0.015 (−2.12*) |

### 3.4 Je Titel - Pearson r, Signal x_T, Rohrenditen

* HAC-p < 0.05 (** < 0.01, *** < 0.001), † = hält Benjamini-Hochberg (q = 5 %) über die 125 Tests der Familie.

| Titel | Zone | Typ | n | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| RWE.DE | DE_LU | generators | 2348 | −0.006 | −0.013 | −0.005 | −0.019 | −0.008 |
| EOAN.DE | DE_LU | grid_retail | 2348 | −0.033 | −0.001 | 0.006 | −0.036 | −0.041 |
| ENGI.PA | FR | generators | 2352 | −0.041 | −0.051* | −0.033 | −0.020 | −0.014 |
| IBE.MC | ES | generators | 2362 | −0.020 | −0.027 | 0.002 | 0.022 | 0.018 |
| ENEL.MI | IT_NORD | generators | 2346 | −0.027 | −0.038 | −0.006 | −0.020 | −0.039 |
| EDP.LS | PT | generators | 2347 | −0.025 | −0.019 | −0.020 | 0.035 | 0.015 |
| VER.VI | AT | generators | 2324 | 0.013 | −0.002 | −0.033 | −0.009 | −0.013 |
| FORTUM.HE | FI | generators | 2335 | 0.028 | 0.004 | 0.016 | 0.003 | −0.007 |
| ELE.MC | ES | generators | 2362 | −0.037 | −0.027 | −0.010 | 0.038* | 0.026 |
| NTGY.MC | ES | generators | 2362 | 0.001 | −0.020 | −0.008 | 0.042* | 0.019 |
| A2A.MI | IT_NORD | generators | 2346 | −0.015 | −0.025 | 0.009 | −0.005 | −0.009 |
| IRE.MI | IT_NORD | generators | 2346 | −0.028 | −0.037 | −0.006 | −0.015 | −0.034 |
| ACE.MI | IT_CSUD | generators | 2346 | −0.039 | −0.043* | 0.008 | 0.006 | −0.032 |
| HER.MI | IT_NORD | generators | 2346 | −0.022 | −0.004 | 0.005 | −0.023 | −0.024 |
| EVN.VI | AT | generators | 2324 | −0.015 | −0.030 | −0.024 | 0.015 | −0.003 |
| TRN.MI | IT_NORD | networks | 2346 | −0.010 | −0.026 | −0.005 | −0.018 | −0.025 |
| SRG.MI | IT_NORD | networks | 2328 | −0.023 | −0.044 | −0.012 | −0.028 | −0.038* |
| RED.MC | ES | networks | 2362 | −0.029 | −0.027 | −0.015 | 0.017 | −0.006 |
| ENG.MC | ES | networks | 2362 | −0.014 | −0.027 | −0.027 | −0.003 | 0.005 |
| ELI.BR | BE | networks | 2352 | −0.023 | −0.036 | −0.014 | −0.016 | −0.007 |
| RENE.LS | PT | networks | 2347 | −0.009 | −0.028 | −0.005 | 0.022 | 0.017 |
| IG.MI | IT_NORD | networks | 1987 | −0.025 | −0.068** | −0.030 | −0.042 | −0.051* |
| EDPR.LS | ES | generators | 2362 | −0.000 | 0.007 | 0.006 | 0.048* | 0.021 |
| ERG.MI | IT_SUD | generators | 2346 | 0.003 | −0.013 | 0.023 | 0.036 | −0.005 |
| SLR.MC | ES | generators | 2362 | 0.019 | 0.028 | 0.008 | 0.032 | 0.031 |

### 3.5 Je Titel - Pearson r, Signal x_T, relative Renditen (vs. Leave-Region-out)

| Titel | Zone | Typ | n | Lag -1 (Placebo) | Lag +0 (T) | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| RWE.DE | DE_LU | generators | 2348 | 0.006 | −0.014 | 0.001 | −0.011 | −0.002 |
| EOAN.DE | DE_LU | grid_retail | 2348 | −0.025 | 0.002 | 0.018 | −0.030 | −0.043 |
| ENGI.PA | FR | generators | 2352 | −0.049 | −0.050* | −0.025 | −0.020 | −0.020 |
| IBE.MC | ES | generators | 2362 | 0.002 | −0.010 | 0.011 | 0.003 | 0.023 |
| ENEL.MI | IT_NORD | generators | 2346 | −0.053 | −0.049* | −0.014 | −0.046* | −0.061* |
| EDP.LS | PT | generators | 2347 | −0.011 | −0.003 | −0.020 | 0.023 | 0.019 |
| VER.VI | AT | generators | 2324 | 0.023 | 0.008 | −0.026 | −0.001 | −0.005 |
| FORTUM.HE | FI | generators | 2335 | 0.027 | 0.003 | 0.019 | −0.007 | −0.019 |
| ELE.MC | ES | generators | 2362 | −0.022 | −0.012 | −0.007 | 0.027 | 0.033 |
| NTGY.MC | ES | generators | 2362 | 0.023 | −0.004 | −0.005 | 0.032 | 0.022 |
| A2A.MI | IT_NORD | generators | 2346 | −0.032 | −0.027 | 0.007 | −0.021 | −0.015 |
| IRE.MI | IT_NORD | generators | 2346 | −0.044* | −0.039 | −0.011 | −0.031 | −0.044* |
| ACE.MI | IT_CSUD | generators | 2346 | −0.053* | −0.036 | −0.001 | −0.011 | −0.047* |
| HER.MI | IT_NORD | generators | 2346 | −0.040* | 0.001 | 0.002 | −0.043* | −0.033 |
| EVN.VI | AT | generators | 2324 | −0.006 | −0.020 | −0.011 | 0.029 | 0.009 |
| TRN.MI | IT_NORD | networks | 2346 | −0.028 | −0.029 | −0.012 | −0.043* | −0.039 |
| SRG.MI | IT_NORD | networks | 2328 | −0.044* | −0.053* | −0.023 | −0.053** | −0.056** |
| RED.MC | ES | networks | 2362 | −0.007 | −0.008 | −0.012 | −0.004 | −0.010 |
| ENG.MC | ES | networks | 2362 | 0.007 | −0.010 | −0.027 | −0.026 | 0.004 |
| ELI.BR | BE | networks | 2352 | 0.004 | −0.029 | 0.005 | −0.003 | 0.005 |
| RENE.LS | PT | networks | 2347 | 0.016 | −0.001 | 0.003 | −0.005 | 0.017 |
| IG.MI | IT_NORD | networks | 1987 | −0.035 | −0.060** | −0.033 | −0.046* | −0.049* |
| EDPR.LS | ES | generators | 2362 | 0.017 | 0.024 | 0.012 | 0.041* | 0.024 |
| ERG.MI | IT_SUD | generators | 2346 | −0.000 | 0.005 | 0.023 | 0.031 | −0.008 |
| SLR.MC | ES | generators | 2362 | 0.029 | 0.038 | 0.010 | 0.026 | 0.032 |

### 3.6 Multiple Testing je Familie

| Signal | Rendite | Tests | nominal p < 0.05 | erwartet unter H0 | BH-signifikant (q = 5 %) |
|---|---|---|---|---|---|
| deviation | raw | 125 | 8 | 6.2 | 0 |
| deviation | relative | 125 | 19 | 6.2 | 0 |
| dod | raw | 125 | 11 | 6.2 | 0 |
| dod | relative | 125 | 12 | 6.2 | 0 |

## 4. Event-Study (|x_T| ≥ 30 %, Fenster [−1, +5])

Titel-Ereignisse: Marktmodell 3062, Constant-Mean 3062. Zelle: CAAR (datum-geclustert, t; * p < 0.05) und Anzahl Ereignisdaten. [+1,+5] = Drift ab Schluss T (handelbar, da Preis um 13:00 bekannt).

### 4.1 Marktmodell vs. Leave-Region-out-Benchmark (primär, sektorneutral)

| Ereignis | Gruppe | Titel-Ev. | [-1,+5] | [-1,-1] | [0,0] | [0,+1] | [+1,+5] |
|---|---|---|---|---|---|---|---|
| spike | generators | 1100 | +0.27 % (t 1.72, 365 Tage) | +0.12 % (t 2.01*, 364 Tage) | −0.00 % (t −0.01, 364 Tage) | −0.08 % (t −0.86, 365 Tage) | +0.14 % (t 1.04, 365 Tage) |
| spike | networks | 423 | −0.29 % (t −1.59, 199 Tage) | −0.05 % (t −0.76, 199 Tage) | −0.07 % (t −0.83, 199 Tage) | −0.12 % (t −1.10, 199 Tage) | −0.17 % (t −1.24, 199 Tage) |
| spike | grid_retail | 86 | −0.02 % (t −0.05, 86 Tage) | −0.33 % (t −2.75**, 86 Tage) | +0.04 % (t 0.26, 85 Tage) | +0.01 % (t 0.04, 86 Tage) | +0.27 % (t 0.78, 86 Tage) |
| spike | all | 1609 | +0.19 % (t 1.42, 392 Tage) | +0.08 % (t 1.52, 391 Tage) | −0.01 % (t −0.14, 391 Tage) | −0.07 % (t −0.83, 392 Tage) | +0.12 % (t 0.97, 392 Tage) |
| drop | generators | 1015 | −0.14 % (t −0.69, 357 Tage) | −0.04 % (t −0.51, 357 Tage) | +0.01 % (t 0.16, 356 Tage) | −0.03 % (t −0.26, 357 Tage) | −0.12 % (t −0.73, 357 Tage) |
| drop | networks | 336 | +0.04 % (t 0.14, 160 Tage) | +0.02 % (t 0.30, 160 Tage) | +0.00 % (t 0.01, 160 Tage) | +0.08 % (t 0.72, 160 Tage) | +0.01 % (t 0.06, 160 Tage) |
| drop | grid_retail | 102 | +0.19 % (t 0.59, 102 Tage) | +0.04 % (t 0.35, 101 Tage) | −0.05 % (t −0.50, 101 Tage) | −0.22 % (t −1.35, 102 Tage) | +0.20 % (t 0.82, 102 Tage) |
| drop | all | 1453 | −0.11 % (t −0.57, 371 Tage) | −0.03 % (t −0.54, 371 Tage) | +0.02 % (t 0.25, 370 Tage) | −0.02 % (t −0.19, 371 Tage) | −0.09 % (t −0.62, 371 Tage) |

### 4.2 Constant-Mean-Modell (absolute Reaktion inkl. Markt/Sektor)

| Ereignis | Gruppe | Titel-Ev. | [-1,+5] | [-1,-1] | [0,0] | [0,+1] | [+1,+5] |
|---|---|---|---|---|---|---|---|
| spike | generators | 1100 | +0.31 % (t 1.55, 365 Tage) | +0.11 % (t 1.33, 364 Tage) | +0.06 % (t 0.67, 364 Tage) | −0.00 % (t −0.03, 365 Tage) | +0.15 % (t 0.88, 365 Tage) |
| spike | networks | 423 | −0.21 % (t −0.93, 199 Tage) | −0.05 % (t −0.61, 199 Tage) | −0.03 % (t −0.30, 199 Tage) | −0.06 % (t −0.39, 199 Tage) | −0.12 % (t −0.72, 199 Tage) |
| spike | grid_retail | 86 | −0.33 % (t −0.75, 86 Tage) | −0.31 % (t −2.06*, 86 Tage) | +0.05 % (t 0.29, 85 Tage) | +0.04 % (t 0.19, 86 Tage) | −0.07 % (t −0.17, 86 Tage) |
| spike | all | 1609 | +0.23 % (t 1.26, 392 Tage) | +0.07 % (t 0.98, 391 Tage) | +0.05 % (t 0.71, 391 Tage) | +0.01 % (t 0.08, 392 Tage) | +0.10 % (t 0.68, 392 Tage) |
| drop | generators | 1015 | −0.13 % (t −0.54, 357 Tage) | −0.02 % (t −0.25, 357 Tage) | +0.00 % (t 0.03, 356 Tage) | −0.08 % (t −0.58, 357 Tage) | −0.12 % (t −0.58, 357 Tage) |
| drop | networks | 336 | +0.04 % (t 0.13, 160 Tage) | +0.05 % (t 0.46, 160 Tage) | −0.07 % (t −0.65, 160 Tage) | −0.04 % (t −0.24, 160 Tage) | +0.07 % (t 0.21, 160 Tage) |
| drop | grid_retail | 102 | +0.09 % (t 0.21, 102 Tage) | +0.04 % (t 0.26, 101 Tage) | −0.19 % (t −1.30, 101 Tage) | −0.40 % (t −1.61, 102 Tage) | +0.24 % (t 0.71, 102 Tage) |
| drop | all | 1453 | −0.06 % (t −0.26, 371 Tage) | −0.01 % (t −0.16, 371 Tage) | −0.01 % (t −0.09, 370 Tage) | −0.07 % (t −0.51, 371 Tage) | −0.04 % (t −0.22, 371 Tage) |

### 4.3 Kontrast Erzeuger − Netze innerhalb derselben Zone und desselben Ereignisses

| Modell | Ereignis | Fenster | Zonen | Zonen-Ereignisse | Differenz | t | p | p Wilcoxon |
|---|---|---|---|---|---|---|---|---|
| constant_mean | drop | [-1,+5] | ES,IT_NORD,PT | 161 | +0.36 % | 1.39 | 0.167 | 0.309 |
| constant_mean | drop | [0,0] | ES,IT_NORD,PT | 161 | +0.17 % | 1.48 | 0.142 | 0.124 |
| constant_mean | drop | [+1,+5] | ES,IT_NORD,PT | 161 | +0.03 % | 0.16 | 0.870 | 0.772 |
| constant_mean | spike | [-1,+5] | ES,IT_NORD,PT | 182 | +0.50 % | 1.87 | 0.064 | 0.060 |
| constant_mean | spike | [0,0] | ES,IT_NORD,PT | 182 | +0.09 % | 1.05 | 0.294 | 0.553 |
| constant_mean | spike | [+1,+5] | ES,IT_NORD,PT | 182 | +0.41 % | 1.75 | 0.082 | 0.043 |
| market_model | drop | [-1,+5] | ES,IT_NORD,PT | 161 | +0.33 % | 1.27 | 0.207 | 0.377 |
| market_model | drop | [0,0] | ES,IT_NORD,PT | 161 | +0.16 % | 1.39 | 0.166 | 0.114 |
| market_model | drop | [+1,+5] | ES,IT_NORD,PT | 161 | +0.05 % | 0.20 | 0.841 | 0.933 |
| market_model | spike | [-1,+5] | ES,IT_NORD,PT | 182 | +0.53 % | 2.05 | 0.042 | 0.031 |
| market_model | spike | [0,0] | ES,IT_NORD,PT | 182 | +0.08 % | 0.97 | 0.333 | 0.691 |
| market_model | spike | [+1,+5] | ES,IT_NORD,PT | 182 | +0.37 % | 1.62 | 0.107 | 0.050 |

### 4.4 Je Zone (Marktmodell, alle Titel der Zone)

| Ereignis | Zone | Titel-Ev. | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|
| spike | AT | 138 | −0.56 % (t −1.26, 69 Tage) | +0.01 % (t 0.05, 68 Tage) | −0.54 % (t −1.35, 69 Tage) |
| spike | BE | 89 | −0.10 % (t −0.28, 89 Tage) | +0.04 % (t 0.25, 89 Tage) | −0.04 % (t −0.13, 89 Tage) |
| spike | DE_LU | 172 | −0.06 % (t −0.15, 86 Tage) | +0.11 % (t 0.75, 85 Tage) | +0.12 % (t 0.37, 86 Tage) |
| spike | ES | 490 | +0.38 % (t 1.66, 70 Tage) | +0.16 % (t 2.03*, 70 Tage) | +0.27 % (t 1.43, 70 Tage) |
| spike | FI | 107 | +0.94 % (t 2.73**, 107 Tage) | −0.03 % (t −0.19, 105 Tage) | +0.58 % (t 1.73, 107 Tage) |
| spike | FR | 94 | −0.17 % (t −0.40, 94 Tage) | +0.04 % (t 0.41, 94 Tage) | −0.17 % (t −0.45, 94 Tage) |
| spike | IT_CSUD | 38 | −1.05 % (t −1.90, 38 Tage) | −0.25 % (t −1.31, 38 Tage) | −0.68 % (t −1.36, 38 Tage) |
| spike | IT_NORD | 312 | −0.39 % (t −1.43, 46 Tage) | −0.29 % (t −2.48*, 46 Tage) | −0.15 % (t −0.71, 46 Tage) |
| spike | IT_SUD | 37 | +0.87 % (t 1.52, 37 Tage) | +0.23 % (t 0.82, 37 Tage) | +0.60 % (t 1.35, 37 Tage) |
| spike | PT | 132 | +0.28 % (t 1.11, 66 Tage) | +0.03 % (t 0.42, 66 Tage) | +0.13 % (t 0.61, 66 Tage) |
| drop | AT | 144 | −0.06 % (t −0.16, 72 Tage) | −0.23 % (t −1.34, 68 Tage) | +0.01 % (t 0.03, 72 Tage) |
| drop | BE | 75 | +0.20 % (t 0.38, 75 Tage) | +0.09 % (t 0.54, 75 Tage) | −0.04 % (t −0.09, 75 Tage) |
| drop | DE_LU | 204 | −0.12 % (t −0.42, 102 Tage) | −0.06 % (t −0.60, 101 Tage) | −0.12 % (t −0.47, 102 Tage) |
| drop | ES | 518 | −0.09 % (t −0.40, 74 Tage) | +0.02 % (t 0.21, 74 Tage) | −0.14 % (t −0.68, 74 Tage) |
| drop | FI | 130 | −0.49 % (t −1.04, 130 Tage) | +0.05 % (t 0.27, 129 Tage) | −0.16 % (t −0.42, 130 Tage) |
| drop | FR | 89 | +0.16 % (t 0.55, 89 Tage) | −0.02 % (t −0.21, 89 Tage) | +0.05 % (t 0.21, 89 Tage) |
| drop | IT_CSUD | 16 | +1.26 % (t 1.64, 16 Tage) | +0.09 % (t 0.21, 16 Tage) | +0.92 % (t 1.37, 16 Tage) |
| drop | IT_NORD | 101 | +1.08 % (t 1.54, 15 Tage) | +0.33 % (t 1.56, 15 Tage) | +0.59 % (t 1.01, 15 Tage) |
| drop | IT_SUD | 32 | +0.27 % (t 0.46, 32 Tage) | +0.14 % (t 0.59, 32 Tage) | +0.20 % (t 0.39, 32 Tage) |
| drop | PT | 144 | +0.12 % (t 0.53, 72 Tage) | −0.15 % (t −1.50, 72 Tage) | +0.21 % (t 1.04, 72 Tage) |

### 4.5 Je Exposure-Kategorie (Marktmodell)

| Ereignis | Exposure | Titel-Ev. | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|
| spike | gas_grid | 152 | −0.23 % (t −1.07, 114 Tage) | −0.10 % (t −1.23, 114 Tage) | −0.12 % (t −0.76, 114 Tage) |
| spike | grid_retail | 86 | −0.02 % (t −0.05, 86 Tage) | +0.04 % (t 0.26, 85 Tage) | +0.27 % (t 0.78, 86 Tage) |
| spike | integrated | 923 | +0.18 % (t 1.18, 359 Tage) | −0.05 % (t −0.81, 358 Tage) | +0.12 % (t 0.88, 359 Tage) |
| spike | power_grid | 271 | −0.24 % (t −1.28, 199 Tage) | −0.03 % (t −0.40, 199 Tage) | −0.15 % (t −0.99, 199 Tage) |
| spike | renewables | 177 | +0.80 % (t 1.63, 106 Tage) | +0.48 % (t 2.75**, 106 Tage) | +0.35 % (t 0.87, 106 Tage) |
| drop | gas_grid | 100 | +0.16 % (t 0.47, 87 Tage) | +0.12 % (t 1.06, 87 Tage) | +0.12 % (t 0.39, 87 Tage) |
| drop | grid_retail | 102 | +0.19 % (t 0.59, 102 Tage) | −0.05 % (t −0.50, 101 Tage) | +0.20 % (t 0.82, 102 Tage) |
| drop | integrated | 835 | −0.11 % (t −0.55, 339 Tage) | −0.01 % (t −0.10, 338 Tage) | −0.08 % (t −0.45, 339 Tage) |
| drop | power_grid | 236 | +0.01 % (t 0.02, 160 Tage) | −0.03 % (t −0.36, 160 Tage) | −0.01 % (t −0.04, 160 Tage) |
| drop | renewables | 180 | −0.14 % (t −0.33, 104 Tage) | +0.05 % (t 0.33, 104 Tage) | −0.24 % (t −0.61, 104 Tage) |

### 4.6 Je Titel, CAR [−1,+5] (Marktmodell)

| Titel | Zone | Typ | Spike: CAAR (t, n) | Drop: CAAR (t, n) |
|---|---|---|---|---|
| RWE.DE | DE_LU | generators | −0.10 % (−0.21, n 86) | −0.43 % (−1.06, n 102) |
| EOAN.DE | DE_LU | grid_retail | −0.02 % (−0.05, n 86) | +0.19 % (0.59, n 102) |
| ENGI.PA | FR | generators | −0.17 % (−0.40, n 94) | +0.16 % (0.55, n 89) |
| IBE.MC | ES | generators | +0.25 % (0.89, n 70) | −0.16 % (−0.69, n 74) |
| ENEL.MI | IT_NORD | generators | −0.36 % (−0.84, n 46) | +1.20 % (1.18, n 15) |
| EDP.LS | PT | generators | +0.55 % (1.54, n 66) | +0.10 % (0.30, n 72) |
| VER.VI | AT | generators | −0.67 % (−1.26, n 69) | −0.17 % (−0.31, n 72) |
| FORTUM.HE | FI | generators | +0.94 % (2.73, n 107) | −0.49 % (−1.04, n 130) |
| ELE.MC | ES | generators | +0.33 % (1.11, n 70) | +0.01 % (0.04, n 74) |
| NTGY.MC | ES | generators | +0.53 % (1.56, n 70) | +0.39 % (1.00, n 74) |
| A2A.MI | IT_NORD | generators | −0.19 % (−0.48, n 46) | +1.00 % (1.23, n 15) |
| IRE.MI | IT_NORD | generators | −0.30 % (−0.66, n 46) | +2.82 % (3.01, n 15) |
| ACE.MI | IT_CSUD | generators | −1.05 % (−1.90, n 38) | +1.26 % (1.64, n 16) |
| HER.MI | IT_NORD | generators | −0.19 % (−0.43, n 46) | +1.42 % (1.65, n 15) |
| EVN.VI | AT | generators | −0.45 % (−0.92, n 69) | +0.05 % (0.15, n 72) |
| TRN.MI | IT_NORD | networks | −0.44 % (−1.10, n 46) | +0.08 % (0.11, n 15) |
| SRG.MI | IT_NORD | networks | −0.86 % (−2.53, n 46) | +0.85 % (1.16, n 14) |
| RED.MC | ES | networks | −0.03 % (−0.13, n 70) | −0.24 % (−0.82, n 74) |
| ENG.MC | ES | networks | +0.10 % (0.37, n 70) | +0.11 % (0.30, n 74) |
| ELI.BR | BE | networks | −0.10 % (−0.28, n 89) | +0.20 % (0.38, n 75) |
| RENE.LS | PT | networks | +0.01 % (0.04, n 66) | +0.15 % (0.51, n 72) |
| IG.MI | IT_NORD | networks | −0.37 % (−0.83, n 36) | −0.13 % (−0.14, n 12) |
| EDPR.LS | ES | generators | +0.62 % (1.18, n 70) | −0.62 % (−1.37, n 74) |
| ERG.MI | IT_SUD | generators | +0.87 % (1.52, n 37) | +0.27 % (0.46, n 32) |
| SLR.MC | ES | generators | +0.89 % (0.89, n 70) | −0.10 % (−0.11, n 74) |

### 4.7 CAAR-Pfad (Marktmodell, kumuliert ab Tag −1)

| Ereignis | Gruppe | -1 | +0 | +1 | +2 | +3 | +4 | +5 |
|---|---|---|---|---|---|---|---|---|
| spike | generators | +0.12 % | +0.12 % | +0.05 % | +0.05 % | +0.15 % | +0.19 % | +0.27 % |
| spike | networks | −0.05 % | −0.12 % | −0.17 % | −0.13 % | −0.17 % | −0.20 % | −0.29 % |
| drop | generators | −0.04 % | −0.02 % | −0.06 % | −0.04 % | −0.12 % | −0.13 % | −0.14 % |
| drop | networks | +0.02 % | +0.02 % | +0.11 % | +0.11 % | +0.09 % | −0.06 % | +0.04 % |

### 4.8 Teilperioden (Marktmodell)

| Periode | Ereignis | Gruppe | Titel-Ev. | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|---|
| 2015-2019 | spike | generators | 249 | +0.08 % (t 0.31, 96 Tage) | −0.05 % (t −0.40, 95 Tage) | +0.17 % (t 0.80, 96 Tage) |
| 2015-2019 | spike | networks | 92 | −0.03 % (t −0.09, 52 Tage) | +0.05 % (t 0.32, 52 Tage) | −0.09 % (t −0.39, 52 Tage) |
| 2015-2019 | spike | all | 362 | +0.20 % (t 0.80, 109 Tage) | +0.03 % (t 0.29, 108 Tage) | +0.21 % (t 1.17, 109 Tage) |
| 2015-2019 | drop | generators | 263 | −0.17 % (t −0.48, 84 Tage) | −0.01 % (t −0.11, 83 Tage) | −0.13 % (t −0.39, 84 Tage) |
| 2015-2019 | drop | networks | 80 | +0.04 % (t 0.10, 38 Tage) | −0.14 % (t −0.83, 38 Tage) | +0.00 % (t 0.01, 38 Tage) |
| 2015-2019 | drop | all | 376 | −0.08 % (t −0.29, 89 Tage) | −0.06 % (t −0.55, 88 Tage) | −0.04 % (t −0.15, 89 Tage) |
| 2020-2026 | spike | generators | 851 | +0.33 % (t 1.78, 269 Tage) | +0.02 % (t 0.24, 269 Tage) | +0.13 % (t 0.78, 269 Tage) |
| 2020-2026 | spike | networks | 331 | −0.38 % (t −1.79, 147 Tage) | −0.11 % (t −1.22, 147 Tage) | −0.20 % (t −1.18, 147 Tage) |
| 2020-2026 | spike | all | 1247 | +0.19 % (t 1.17, 283 Tage) | −0.02 % (t −0.35, 283 Tage) | +0.08 % (t 0.53, 283 Tage) |
| 2020-2026 | drop | generators | 752 | −0.13 % (t −0.53, 273 Tage) | +0.02 % (t 0.20, 273 Tage) | −0.11 % (t −0.61, 273 Tage) |
| 2020-2026 | drop | networks | 256 | +0.04 % (t 0.11, 122 Tage) | +0.05 % (t 0.47, 122 Tage) | +0.02 % (t 0.05, 122 Tage) |
| 2020-2026 | drop | all | 1077 | −0.11 % (t −0.50, 282 Tage) | +0.04 % (t 0.47, 282 Tage) | −0.11 % (t −0.62, 282 Tage) |

### 4.9 Sensitivität der Schwelle (Marktmodell)

| Schwelle | Ereignis | Gruppe | Titel-Ev. | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|---|
| ±20% | spike | generators | 1775 | +0.02 % (t 0.19, 538 Tage) | +0.02 % (t 0.37, 536 Tage) | −0.08 % (t −0.79, 538 Tage) |
| ±20% | spike | networks | 684 | −0.17 % (t −1.24, 309 Tage) | −0.04 % (t −0.74, 309 Tage) | −0.23 % (t −2.06*, 309 Tage) |
| ±20% | spike | all | 2592 | +0.02 % (t 0.14, 578 Tage) | +0.01 % (t 0.18, 576 Tage) | −0.08 % (t −0.86, 578 Tage) |
| ±20% | drop | generators | 1532 | −0.07 % (t −0.47, 518 Tage) | −0.03 % (t −0.44, 518 Tage) | +0.03 % (t 0.27, 518 Tage) |
| ±20% | drop | networks | 529 | +0.32 % (t 1.78, 244 Tage) | +0.14 % (t 1.55, 244 Tage) | +0.09 % (t 0.65, 244 Tage) |
| ±20% | drop | all | 2199 | +0.02 % (t 0.13, 543 Tage) | +0.00 % (t 0.01, 543 Tage) | +0.08 % (t 0.68, 543 Tage) |
| ±50% | spike | generators | 486 | +0.22 % (t 0.94, 191 Tage) | +0.09 % (t 0.83, 190 Tage) | +0.01 % (t 0.03, 191 Tage) |
| ±50% | spike | networks | 169 | +0.16 % (t 0.56, 83 Tage) | +0.04 % (t 0.29, 83 Tage) | +0.13 % (t 0.58, 83 Tage) |
| ±50% | spike | all | 695 | +0.23 % (t 1.11, 206 Tage) | +0.09 % (t 1.05, 205 Tage) | +0.05 % (t 0.27, 206 Tage) |
| ±50% | drop | generators | 479 | −0.21 % (t −0.80, 198 Tage) | +0.15 % (t 1.42, 198 Tage) | −0.19 % (t −0.83, 198 Tage) |
| ±50% | drop | networks | 163 | +0.07 % (t 0.23, 72 Tage) | +0.12 % (t 1.35, 72 Tage) | −0.23 % (t −0.98, 72 Tage) |
| ±50% | drop | all | 686 | −0.14 % (t −0.57, 201 Tage) | +0.14 % (t 1.38, 201 Tage) | −0.12 % (t −0.61, 201 Tage) |

## 5. Multiple Testing

| Familie | Tests |
|---|---|
| cross_correlation_per_ticker | 500 |
| pooled_correlation | 240 |
| event_study_groups | 80 |
| event_study_zones_exposures_tickers | 140 |
| event_study_contrast_subperiod_sensitivity | 116 |
| total | 1076 |

Event-Study-Gruppentabelle (Marktmodell, BH q = 5 % über 40 Tests): 0 signifikant. Alle Tests zählen als Vorab-Exploration, falls aus diesem Befund ein Trial (N ≥ 6) registriert wird.

## 6. Grenzen (ex ante bekannt)

- **Keine Überraschungsgröße:** x_T misst den DA-Preis gegen ein 20-Tage-Mittel, nicht gegen die Erwartung des Marktes. Wetterprognosen und Forwards kennen einen Großteil der Abweichung vor der Auktion; Reaktionen vor Tag 0 (Lag −1) sind deshalb Antizipation, kein Leakage.
- **Primärzone je Titel:** Mehrzonen-Exposition (Fortum SE, EDPR USA, Enel Endesa/LatAm, RWE/ENGIE international) verdünnt jede Reaktion; Absicherungsquoten (Terminverkäufe 1-3 Jahre voraus) dämpfen die Wirkung von Spot-Preisen auf den Unternehmenswert zusätzlich.
- **Überlappende Information:** gekoppelte Zonen bewegen sich gemeinsam (2021-2023 europaweit); das Datum-Clustering deckt Ereignisse verschiedener Zonen am selben Tag ab, die Leave-Region-out-Rendite entfernt gemeinsame Sektorbewegungen - und damit auch einen europaweit gemeinsamen Preiseffekt.
- **Kalender:** Freitage/Vorfeiertage fehlen als Signaltage (≈ 21 %); nationale Feiertage an geöffneten Börsen (z. B. Pfingstmontag) drücken B(T⁺) - ein vorhersehbarer Kalendereffekt.
- **Kurse:** Tagesschlusskurse (Yahoo) ohne Intraday-Zeitstempel; die Reaktion im Fenster 13:00-17:30 ist von der Vormittagsbewegung nicht zu trennen. 2020-2026 ist für den EUR-Sleeve als Holdout verbraucht (§4d).

## 7. Reproduktion

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.analysis.power_lead_lag_analysis
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_power_lead_lag_analysis.py
```
