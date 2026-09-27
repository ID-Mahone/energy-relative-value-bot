# Clean Spark Spread (CSS) & Margen-Lead-Lag: Gas-/Kohlemarge → EUR-Versorger

Erzeugt 2026-09-27T17:13:10+00:00 von `src/analysis/css_lead_lag_analysis.py` · Code-Commit `8e1b2dbedf` · Spezifikation `css-v1-2026-09-27` (SHA-256 `1fd913df3a5108dc`) · Aktien-Snapshot `2026-09-27` · Rohstoffe und Strompreise mit SHA-256 je Datei in `data/fundamental/css_summary.json`.

**Explorative Messung, kein DSR-Trial:** keine Handelsregel, kein Sharpe, keine Parametersuche; die Spezifikation wurde vor dem ersten Lauf auf echten Aktienrenditen committet (blind). `data/dsr_trial_log.json` unverändert. Tabellen sind generiert; nur Abschnitt 0 ist von Hand geschrieben.

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (27.09.2026, von Hand)

**Kurzfassung: kein belastbarer Margen-Lead-Lag.** Weder die Gas-Marge (CSS) noch die Kohle-Marge (CDS) führt die
Renditen der Versorger an T+1…T+3 in einer Form, die die BH-Korrektur überlebt oder nach Kosten handelbar wäre. Lauf auf
Code-Commit `8e1b2db` (Vorab-Registrierung, Spezifikation `css-v1-2026-09-27` / `1fd913df…` unverändert), einziger Lauf
auf echten Aktienrenditen; 3 242 Handelstage, CSS-Signaltage ab 21.11.2017 (1 780 je Reihe), CDS ab 03.02.2015 bis
29.12.2025 (2 168), 20 Links in 11 Margenreihen, 2 438 entclusterte Reihen-Ereignisse.

**0. Daten.** TTF (`TTF=F`, EUR) gibt es frei erst ab 23.10.2017 → **CSS 2014-2017 fehlt** (NaN, keine Ersatzwerte);
EUA (SendeCO2, EUR) 2014-2026 durchgehend, gegen ICAP (EUR) im Median 0.29 % gleich, ein Tag verworfen (02.05.2024,
−8.9 %); Kohle API2 (`MTF=F`, USD) über den EZB-Kurs desselben Tags in EUR, endet 26.12.2025. Plausibilität der Margen
(Tab. 2): IT_NORD-CSS in jedem Jahr positiv (Gas setzt dort den Preis), DE-CSS bei η = 0.50 meist negativ, CDS DE 2022
+62.5 EUR/MWh (Kohle-Windfall der Gaskrise), ES-CSS 2022-2025 stark negativ (iberischer Gaspreisdeckel senkt den
Strompreis, TTF bleibt - keine echte Kraftwerksmarge). Unabhängige Nachrechnung (eigener Code direkt aus den Parquet-
Dateien, eigene Brennstoff-Zuordnung „letzter Werktag vor dem Auktionstag“): 12 Korrelationen (IBE-CSS, RWE-CDS,
ENEL-CSS, VER-CSS × Lag 1-3) stimmen auf 6 Nachkommastellen, gleiche Beobachtungszahlen.

**1. Kreuzkorrelation (z20 = (M(T⁺) − MA20)/SD20, M(T⁺) ab T 13:00 bekannt).**
- Je Link: **0 von 400 Tests BH-signifikant** (240 Hypothesen-Lags 1-3, 160 Diagnose-Lags −1/0); nominal p < 0.05 bei z20
  2/3 von je 60 (erwartet 3), bei ΔM 5/3. Kleinstes BH-p 0.09 (ΔM).
- Gepoolt, Rohrenditen, **T+1 / T+2 / T+3**: Gas-Erzeuger +0.006 / +0.013 / −0.009 (|t| < 0.9), Kohle −0.010 / −0.005 /
  −0.009, Erneuerbare/Hydro +0.009 / +0.016 / −0.000, Netze (Kontrolle) −0.010 / −0.009 / −0.017 - alle |t| < 1.4,
  R² < 0.03 %. Der einzige nominale Wert ist die **Kontrollgruppe** (Netze relativ, Lag 2: −0.032, t −2.56) - ein
  Zufallstreffer in einer Gruppe ohne Margen-Exposition, keine Ökonomie.
- ΔM (Tagesänderung): Gas-Erzeuger Lag 0 −0.037 (t −1.94), Lag 1 −0.027 (t −1.74) - **falsches Vorzeichen** (steigende
  Marge → fallende Kurse), nicht signifikant.

**2. Event-Study (Expansion > P80 / Kollaps < P20 von M − MA20, rollierend kausal, CAR [−1,+5], Marktmodell).**
- **0 von 50 Gruppentests BH-signifikant** (kleinstes BH-p 0.146), 0 von 120 Link-Tests.
- Gas-Erzeuger: Expansion +0.17 % (t 1.34), Kollaps **+0.19 %** (t 1.28; Drift [+1,+5] +0.26 %, t 2.04) - der Kollaps
  hat das falsche Vorzeichen. Kohle: +0.20 % / −0.16 % (|t| < 1.1). Tag 0 überall |CAAR| ≤ 0.19 %.
- Auffälligster Wert: **Erneuerbare/Hydro nach Margen-Kollaps** [+1,+5] −0.64 % (t −3.00, p 0.003, BH-p 0.146; 293
  Daten) - ökonomisch passend (fallende Capture-Preise), aber: nicht BH-fest, bei Expansion kein Spiegelbild (−0.19 %),
  bei 90/10 nur −0.31 % (t −1.13) und bei 95/5 **+0.17 %** (Vorzeichenwechsel bei extremeren Schocks), getragen von
  SLR/ERG/EDPR (VER sogar negativ nach Expansion, t −2.35). Kein Befund, allenfalls Kandidat für eine neue, vorab
  registrierte Hypothese mit Forward-Test.
- Kontrast Margenverdiener − Netze (gleiche Reihe, gleiches Ereignis; ES, IT_NORD): Expansion +0.25 % (p 0.18),
  Kollaps −0.14 % (p 0.54) - Richtung plausibel, statistisch null.
- Teilperioden: 2017-2019 einziger nominaler Gas-Wert Expansion +0.62 % (t 2.14, 60 Daten); 2020-2026 Gas-Kollaps +0.30 %
  (t 2.11, falsches Vorzeichen). Constant-Mean-Modell und Sensitivität 90/10, 95/5: alle Gruppen |t| < 1.9.

**3. Konsequenz.**
- Execution Reality: Die größten Punktschätzungen (≤ 0.64 % über 5 Tage, instabil im Vorzeichen) liegen im Bereich einer
  Paar-Rundreise (≈ 60-80 bps Spread + FTT) und sind nicht signifikant. Kein handelbares Netto-Alpha.
- Die Hypothese „die Clean Spark / Dark Spread führt Versorgerkurse um 1-3 Handelstage“ ist auf Tagesbasis **verworfen**
  (explorativ, kein DSR-Trial, `data/dsr_trial_log.json` unverändert, MD5 vor/nach dem Lauf identisch). Zusammen mit
  der Preisstudie: weder DA-Preis noch operative Marge tragen einen Informationsvorsprung gegenüber den Aktien - der
  Markt preist Brennstoff- und Strompreise (über Terminkurven und Hedges) bereits ein.
- Für das CSS-Veto folgt: Die Margenreihe ist jetzt sauber (Währung, Einheiten, Timing) und als **Regime-Variable**
  verwendbar (z. B. Veto bei extremem |z20|), aber jede solche Regel ist ein neuer Trial (N ≥ 6) und braucht eine
  Forward-/Paper-Validierung. Die 1 060 Tests dieser Studie zählen (zusätzlich zu den 1 076 der Preisstudie) als
  Vorab-Exploration.
<!-- MANUAL-END -->

## 1. Daten und Formeln

CSS = P_Strom − P_Gas/0.5 − 0.375·P_CO₂ · CDS = P_Strom − (P_Kohle/6.9780)/0.38 − 0.85·P_CO₂ (Kohle EUR/t → EUR/MWh_th über API2 6 000 kcal/kg). Alle Reihen in EUR; Brennstoff/CO₂ = Settlement des letzten Handelstags **vor** dem Auktionstag (bekannt ab 18:00, strikt vor Gate Closure 12:00).

| Reihe | Quelle | Symbol | Quellwährung | Einheit | gültig ab | bis |
|---|---|---|---|---|---|---|
| coal | yahoo | `MTF=F` | USD | EUR/t | 2014-01-01 | 2025-12-31 |
| eua | sendeco2 | `EUA` | EUR | EUR/t | 2014-01-01 | 2026-09-25 |
| eua_icap | icap | `33,34` | EUR | EUR/t | 2014-01-01 | 2026-07-03 |
| eurusd | ecb | `EXR.D.USD.EUR.SP00.A` | USD | USD per EUR | 2014-01-01 | 2026-09-25 |
| ttf | yahoo | `TTF=F` | EUR | EUR/MWh | 2017-10-23 | 2026-09-25 |

EUA-Abgleich SendeCO2 ↔ ICAP (unabhängige EUR-Quelle): 3116 Tage, Median |Δ| 0.29 %, P95 2.75 %, verworfen (> 5 %): 2024-05-02.

## 2. Margen je Zone und Jahr (Baseload, Handelstage, EUR/MWh)

| Zone | Jahr | Strom | CSS | CDS | CSS-Tage | CDS-Tage | Anteil CSS > 0 |
|---|---|---|---|---|---|---|---|
| AT | 2015 | 35.1 | – | 9.3 | 0 | 250 | – |
| AT | 2016 | 31.6 | – | 6.9 | 0 | 256 | – |
| AT | 2017 | 38.2 | −0.3 | 5.1 | 46 | 255 | 0.43 |
| AT | 2018 | 49.8 | −0.6 | 6.9 | 253 | 253 | 0.55 |
| AT | 2019 | 43.1 | 4.3 | 1.2 | 253 | 253 | 0.80 |
| AT | 2020 | 36.5 | 8.2 | −1.0 | 255 | 255 | 0.87 |
| AT | 2021 | 115.2 | 2.1 | 31.8 | 256 | 256 | 0.59 |
| AT | 2022 | 282.9 | −11.7 | 109.8 | 257 | 257 | 0.39 |
| AT | 2023 | 111.5 | −3.4 | −4.3 | 255 | 255 | 0.49 |
| AT | 2024 | 90.3 | −3.1 | −4.3 | 254 | 254 | 0.37 |
| AT | 2025 | 106.9 | 6.1 | 10.7 | 253 | 253 | 0.59 |
| AT | 2026 | 134.1 | 6.3 | −20.9 | 188 | 1 | 0.57 |
| BE | 2015 | 48.1 | – | 22.3 | 0 | 250 | – |
| BE | 2016 | 40.5 | – | 15.8 | 0 | 256 | – |
| BE | 2017 | 48.2 | 25.1 | 15.1 | 46 | 255 | 0.96 |
| BE | 2018 | 58.7 | 8.3 | 15.8 | 253 | 253 | 0.81 |
| BE | 2019 | 42.7 | 4.0 | 0.8 | 253 | 253 | 0.79 |
| BE | 2020 | 34.9 | 6.6 | −2.7 | 255 | 255 | 0.82 |
| BE | 2021 | 111.4 | −1.7 | 28.0 | 256 | 256 | 0.57 |
| BE | 2022 | 264.0 | −30.6 | 90.9 | 257 | 257 | 0.30 |
| BE | 2023 | 105.9 | −9.1 | −9.9 | 255 | 255 | 0.40 |
| BE | 2024 | 77.7 | −15.7 | −16.9 | 254 | 254 | 0.20 |
| BE | 2025 | 89.2 | −11.6 | −6.9 | 253 | 253 | 0.30 |
| BE | 2026 | 117.1 | −10.7 | −30.8 | 188 | 1 | 0.36 |
| DE_LU | 2015 | 35.1 | – | 9.3 | 0 | 250 | – |
| DE_LU | 2016 | 31.6 | – | 6.9 | 0 | 256 | – |
| DE_LU | 2017 | 38.2 | −0.3 | 5.1 | 46 | 255 | 0.43 |
| DE_LU | 2018 | 48.0 | −2.4 | 5.2 | 253 | 253 | 0.45 |
| DE_LU | 2019 | 41.4 | 2.7 | −0.5 | 253 | 253 | 0.71 |
| DE_LU | 2020 | 34.2 | 5.9 | −3.3 | 255 | 255 | 0.76 |
| DE_LU | 2021 | 105.3 | −7.8 | 21.9 | 256 | 256 | 0.47 |
| DE_LU | 2022 | 257.6 | −37.0 | 84.5 | 257 | 257 | 0.30 |
| DE_LU | 2023 | 104.2 | −10.7 | −11.6 | 255 | 255 | 0.42 |
| DE_LU | 2024 | 87.6 | −5.8 | −7.0 | 254 | 254 | 0.36 |
| DE_LU | 2025 | 97.1 | −3.7 | 1.0 | 253 | 253 | 0.43 |
| DE_LU | 2026 | 118.5 | −9.2 | −48.2 | 188 | 1 | 0.40 |
| ES | 2014 | 51.2 | – | 23.5 | 0 | 11 | – |
| ES | 2015 | 53.0 | – | 27.1 | 0 | 251 | – |
| ES | 2016 | 42.1 | – | 17.4 | 0 | 256 | – |
| ES | 2017 | 54.2 | 19.0 | 21.0 | 46 | 255 | 0.98 |
| ES | 2018 | 59.1 | 8.7 | 16.3 | 253 | 253 | 0.93 |
| ES | 2019 | 49.4 | 10.7 | 7.6 | 253 | 253 | 0.94 |
| ES | 2020 | 35.9 | 7.6 | −1.6 | 255 | 255 | 0.85 |
| ES | 2021 | 116.8 | 3.7 | 33.4 | 256 | 256 | 0.70 |
| ES | 2022 | 173.2 | −121.4 | 0.1 | 257 | 257 | 0.21 |
| ES | 2023 | 93.8 | −21.2 | −22.1 | 255 | 255 | 0.36 |
| ES | 2024 | 68.5 | −24.9 | −26.1 | 254 | 254 | 0.26 |
| ES | 2025 | 71.4 | −29.4 | −24.7 | 253 | 253 | 0.22 |
| ES | 2026 | 79.0 | −48.8 | −20.0 | 188 | 1 | 0.07 |
| FI | 2014 | 43.9 | – | 16.1 | 0 | 8 | – |
| FI | 2015 | 33.1 | – | 7.2 | 0 | 251 | – |
| FI | 2016 | 35.1 | – | 10.4 | 0 | 256 | – |
| FI | 2017 | 35.3 | −7.3 | 2.2 | 46 | 255 | 0.09 |
| FI | 2018 | 49.2 | −1.2 | 6.3 | 253 | 253 | 0.46 |
| FI | 2019 | 47.4 | 8.6 | 5.5 | 253 | 253 | 0.85 |
| FI | 2020 | 32.7 | 4.4 | −4.9 | 255 | 255 | 0.64 |
| FI | 2021 | 80.5 | −32.6 | −2.9 | 256 | 256 | 0.20 |
| FI | 2022 | 174.1 | −120.5 | 1.0 | 257 | 257 | 0.11 |
| FI | 2023 | 62.9 | −52.0 | −52.9 | 255 | 255 | 0.12 |
| FI | 2024 | 52.9 | −40.5 | −41.8 | 254 | 254 | 0.18 |
| FI | 2025 | 48.2 | −52.6 | −47.9 | 253 | 253 | 0.13 |
| FI | 2026 | 68.2 | −59.6 | −64.7 | 188 | 1 | 0.18 |
| FR | 2015 | 41.9 | – | 16.0 | 0 | 250 | – |
| FR | 2016 | 40.3 | – | 15.6 | 0 | 256 | – |
| FR | 2017 | 48.5 | 22.9 | 15.3 | 46 | 255 | 0.98 |
| FR | 2018 | 53.8 | 3.4 | 11.0 | 253 | 253 | 0.68 |
| FR | 2019 | 42.7 | 3.9 | 0.8 | 253 | 253 | 0.77 |
| FR | 2020 | 35.4 | 7.1 | −2.2 | 255 | 255 | 0.78 |
| FR | 2021 | 116.7 | 3.6 | 33.3 | 256 | 256 | 0.59 |
| FR | 2022 | 297.5 | 2.9 | 124.3 | 257 | 257 | 0.54 |
| FR | 2023 | 105.8 | −9.1 | −10.0 | 255 | 255 | 0.40 |
| FR | 2024 | 63.8 | −29.6 | −30.8 | 254 | 254 | 0.12 |
| FR | 2025 | 66.7 | −34.1 | −29.5 | 253 | 253 | 0.13 |
| FR | 2026 | 89.0 | −38.8 | −34.9 | 188 | 1 | 0.15 |
| IT_NORD | 2015 | 55.3 | – | 29.5 | 0 | 250 | – |
| IT_NORD | 2016 | 45.0 | – | 20.3 | 0 | 256 | – |
| IT_NORD | 2017 | 57.7 | 28.7 | 24.5 | 46 | 255 | 1.00 |
| IT_NORD | 2018 | 63.4 | 13.0 | 20.6 | 253 | 253 | 0.98 |
| IT_NORD | 2019 | 54.1 | 15.4 | 12.2 | 253 | 253 | 0.99 |
| IT_NORD | 2020 | 40.5 | 12.2 | 3.0 | 255 | 255 | 0.98 |
| IT_NORD | 2021 | 131.1 | 18.0 | 47.7 | 256 | 256 | 0.93 |
| IT_NORD | 2022 | 323.2 | 28.6 | 150.1 | 257 | 257 | 0.79 |
| IT_NORD | 2023 | 132.4 | 17.5 | 16.6 | 255 | 255 | 0.93 |
| IT_NORD | 2024 | 111.2 | 17.8 | 16.6 | 254 | 254 | 0.97 |
| IT_NORD | 2025 | 120.8 | 20.0 | 24.6 | 253 | 253 | 0.96 |
| IT_NORD | 2026 | 152.3 | 24.6 | 2.8 | 188 | 1 | 0.94 |
| IT_SUD | 2015 | 51.4 | – | 25.5 | 0 | 250 | – |
| IT_SUD | 2016 | 41.3 | – | 16.6 | 0 | 256 | – |
| IT_SUD | 2017 | 51.5 | 20.2 | 18.4 | 46 | 255 | 0.98 |
| IT_SUD | 2018 | 61.0 | 10.6 | 18.2 | 253 | 253 | 0.94 |
| IT_SUD | 2019 | 52.6 | 13.8 | 10.7 | 253 | 253 | 0.94 |
| IT_SUD | 2020 | 41.0 | 12.7 | 3.4 | 255 | 255 | 0.97 |
| IT_SUD | 2021 | 127.8 | 14.7 | 44.4 | 256 | 256 | 0.89 |
| IT_SUD | 2022 | 308.1 | 13.5 | 134.9 | 257 | 257 | 0.72 |
| IT_SUD | 2023 | 128.9 | 14.0 | 13.1 | 255 | 255 | 0.84 |
| IT_SUD | 2024 | 112.4 | 19.0 | 17.8 | 254 | 254 | 0.94 |
| IT_SUD | 2025 | 119.2 | 18.3 | 23.0 | 253 | 253 | 0.92 |
| IT_SUD | 2026 | 147.5 | 19.7 | −1.6 | 188 | 1 | 0.86 |
| PT | 2014 | 51.6 | – | 23.9 | 0 | 12 | – |
| PT | 2015 | 53.1 | – | 27.2 | 0 | 250 | – |
| PT | 2016 | 41.8 | – | 17.0 | 0 | 256 | – |
| PT | 2017 | 54.3 | 19.6 | 21.1 | 46 | 255 | 1.00 |
| PT | 2018 | 59.2 | 8.8 | 16.3 | 253 | 253 | 0.94 |
| PT | 2019 | 49.6 | 10.8 | 7.7 | 253 | 253 | 0.94 |
| PT | 2020 | 35.9 | 7.6 | −1.7 | 255 | 255 | 0.85 |
| PT | 2021 | 116.8 | 3.7 | 33.4 | 256 | 256 | 0.70 |
| PT | 2022 | 173.3 | −121.3 | 0.1 | 257 | 257 | 0.20 |
| PT | 2023 | 94.1 | −20.9 | −21.8 | 255 | 255 | 0.36 |
| PT | 2024 | 69.0 | −24.5 | −25.7 | 254 | 254 | 0.26 |
| PT | 2025 | 72.5 | −28.3 | −23.7 | 253 | 253 | 0.22 |
| PT | 2026 | 79.2 | −48.5 | −20.0 | 188 | 1 | 0.07 |

## 3. Signal je Margenreihe

| Reihe | Signaltage | mit z20 | ab | bis | Ø Marge | SD dev | |z| > 2 | Expansion-Tage (roh) | Kollaps-Tage (roh) | Events Exp. | Events Koll. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cds:AT | 2565 | 2168 | 2015-02-03 | 2025-12-29 | 16.4 | 32.4 | +10.0 % | 470 | 449 | 128 | 127 |
| cds:DE_LU | 2565 | 2168 | 2015-02-03 | 2025-12-29 | 10.8 | 36.2 | +8.5 % | 458 | 449 | 129 | 126 |
| cds:FI | 2565 | 2168 | 2015-02-03 | 2025-12-29 | −11.0 | 44.7 | +8.6 % | 455 | 472 | 128 | 139 |
| css:AT | 2565 | 1780 | 2017-11-21 | 2026-09-24 | 1.3 | 27.4 | +9.8 % | 366 | 366 | 90 | 113 |
| css:BE | 2565 | 1780 | 2017-11-21 | 2026-09-24 | −5.6 | 30.8 | +9.7 % | 386 | 351 | 99 | 111 |
| css:DE_LU | 2565 | 1780 | 2017-11-21 | 2026-09-24 | −6.9 | 34.1 | +8.9 % | 365 | 350 | 98 | 114 |
| css:ES | 2565 | 1780 | 2017-11-21 | 2026-09-24 | −22.4 | 26.9 | +8.9 % | 375 | 372 | 97 | 108 |
| css:FR | 2565 | 1780 | 2017-11-21 | 2026-09-24 | −7.9 | 31.1 | +10.8 % | 390 | 362 | 99 | 113 |
| css:IT_NORD | 2565 | 1780 | 2017-11-21 | 2026-09-24 | 19.2 | 20.3 | +10.0 % | 376 | 356 | 96 | 103 |
| css:IT_SUD | 2565 | 1780 | 2017-11-21 | 2026-09-24 | 15.4 | 18.2 | +9.9 % | 381 | 353 | 103 | 109 |
| css:PT | 2565 | 1780 | 2017-11-21 | 2026-09-24 | −22.1 | 26.9 | +9.1 % | 382 | 377 | 103 | 105 |

## 4. Gepoolte Korrelation - Signal z20, Periode all

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 10671 | −0.032 (−1.89) | −0.008 (−0.48) | 0.006 (0.38) | 0.013 (0.89) | −0.009 (−0.57) |
| raw | coal_generator | 3 | 6440 | 0.001 (0.05) | −0.011 (−0.66) | −0.010 (−0.65) | −0.005 (−0.31) | −0.009 (−0.57) |
| raw | renewable_capture | 4 | 7102 | −0.016 (−1.09) | 0.008 (0.55) | 0.009 (0.65) | 0.016 (1.09) | −0.000 (−0.01) |
| raw | control_network | 7 | 12448 | −0.010 (−0.71) | −0.009 (−0.56) | −0.010 (−0.72) | −0.009 (−0.60) | −0.017 (−1.35) |
| raw | margin_earners | 13 | 24212 | −0.019 (−1.52) | −0.004 (−0.32) | 0.002 (0.20) | 0.009 (0.81) | −0.006 (−0.57) |
| relative | gas_generator | 6 | 10671 | −0.016 (−1.25) | −0.016 (−1.46) | −0.006 (−0.52) | −0.008 (−0.74) | −0.013 (−1.14) |
| relative | coal_generator | 3 | 6440 | 0.004 (0.32) | −0.006 (−0.42) | −0.007 (−0.56) | 0.003 (0.25) | −0.002 (−0.16) |
| relative | renewable_capture | 4 | 7102 | −0.001 (−0.09) | 0.014 (0.98) | 0.005 (0.45) | 0.005 (0.40) | 0.000 (0.01) |
| relative | control_network | 7 | 12448 | 0.013 (0.92) | −0.013 (−0.90) | −0.019 (−1.43) | −0.032 (−2.56*) | −0.012 (−0.91) |
| relative | margin_earners | 13 | 24212 | −0.006 (−0.77) | −0.005 (−0.61) | −0.003 (−0.38) | −0.001 (−0.15) | −0.006 (−0.83) |

## 4. Gepoolte Korrelation - Signal z20, Periode 2017-2019

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 2510 | −0.027 (−0.83) | 0.026 (0.82) | 0.009 (0.29) | −0.042 (−1.39) | 0.005 (0.15) |
| raw | coal_generator | 3 | 1774 | 0.002 (0.06) | −0.023 (−0.75) | −0.017 (−0.58) | 0.000 (0.00) | 0.005 (0.17) |
| raw | renewable_capture | 4 | 1664 | −0.027 (−0.98) | −0.007 (−0.29) | −0.005 (−0.20) | −0.044 (−1.73) | −0.002 (−0.06) |
| raw | control_network | 7 | 2930 | −0.034 (−1.01) | 0.007 (0.21) | −0.046 (−1.48) | −0.058 (−2.21*) | −0.036 (−1.53) |
| raw | margin_earners | 13 | 5945 | −0.018 (−0.85) | 0.002 (0.10) | −0.003 (−0.13) | −0.030 (−1.55) | 0.003 (0.13) |
| relative | gas_generator | 6 | 2510 | 0.010 (0.35) | 0.018 (0.74) | −0.001 (−0.05) | −0.023 (−0.94) | 0.019 (0.77) |
| relative | coal_generator | 3 | 1774 | −0.006 (−0.24) | −0.019 (−0.76) | −0.010 (−0.41) | 0.010 (0.39) | 0.019 (0.69) |
| relative | renewable_capture | 4 | 1664 | −0.010 (−0.40) | −0.005 (−0.25) | −0.009 (−0.37) | −0.030 (−1.24) | 0.002 (0.10) |
| relative | control_network | 7 | 2930 | 0.016 (0.65) | 0.003 (0.10) | −0.053 (−2.30*) | −0.033 (−1.43) | −0.034 (−1.51) |
| relative | margin_earners | 13 | 5945 | −0.000 (−0.03) | 0.001 (0.04) | −0.006 (−0.38) | −0.015 (−0.91) | 0.015 (0.81) |

## 4. Gepoolte Korrelation - Signal z20, Periode 2020-2026

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 8163 | −0.034 (−1.72) | −0.015 (−0.81) | 0.005 (0.27) | 0.024 (1.45) | −0.013 (−0.70) |
| raw | coal_generator | 3 | 3615 | −0.010 (−0.50) | −0.005 (−0.24) | −0.004 (−0.19) | −0.007 (−0.36) | −0.021 (−1.03) |
| raw | renewable_capture | 4 | 5438 | −0.012 (−0.71) | 0.012 (0.68) | 0.012 (0.76) | 0.028 (1.69) | 0.000 (0.03) |
| raw | control_network | 7 | 9518 | −0.005 (−0.29) | −0.013 (−0.72) | −0.002 (−0.10) | 0.003 (0.19) | −0.013 (−0.90) |
| raw | margin_earners | 13 | 17216 | −0.022 (−1.44) | −0.004 (−0.29) | 0.005 (0.35) | 0.019 (1.35) | −0.010 (−0.77) |
| relative | gas_generator | 6 | 8163 | −0.022 (−1.57) | −0.024 (−2.00*) | −0.007 (−0.59) | −0.005 (−0.45) | −0.023 (−1.77) |
| relative | coal_generator | 3 | 3615 | −0.000 (−0.01) | −0.012 (−0.61) | −0.004 (−0.20) | −0.005 (−0.28) | −0.025 (−1.33) |
| relative | renewable_capture | 4 | 5438 | 0.003 (0.22) | 0.019 (1.10) | 0.008 (0.60) | 0.013 (0.93) | −0.000 (−0.01) |
| relative | control_network | 7 | 9518 | 0.012 (0.71) | −0.017 (−1.03) | −0.010 (−0.65) | −0.032 (−2.18*) | −0.007 (−0.43) |
| relative | margin_earners | 13 | 17216 | −0.010 (−0.98) | −0.008 (−0.89) | −0.002 (−0.17) | 0.001 (0.07) | −0.016 (−1.84) |

## 4. Gepoolte Korrelation - Signal ΔM (dod), Periode all

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 10760 | −0.017 (−1.05) | −0.037 (−1.94) | −0.027 (−1.74) | 0.009 (0.44) | −0.008 (−0.51) |
| raw | coal_generator | 3 | 6577 | −0.013 (−0.69) | −0.003 (−0.14) | −0.001 (−0.07) | 0.011 (0.74) | −0.019 (−1.18) |
| raw | renewable_capture | 4 | 7160 | −0.012 (−0.83) | −0.007 (−0.39) | −0.021 (−1.43) | −0.012 (−0.77) | −0.002 (−0.14) |
| raw | control_network | 7 | 12553 | 0.013 (0.78) | −0.026 (−1.78) | −0.022 (−1.26) | −0.005 (−0.28) | −0.022 (−1.74) |
| raw | margin_earners | 13 | 24496 | −0.015 (−1.13) | −0.019 (−1.19) | −0.018 (−1.47) | 0.004 (0.25) | −0.009 (−0.87) |
| relative | gas_generator | 6 | 10760 | −0.011 (−0.88) | −0.020 (−1.64) | −0.010 (−0.79) | 0.016 (1.40) | 0.001 (0.09) |
| relative | coal_generator | 3 | 6577 | −0.001 (−0.06) | 0.008 (0.38) | 0.006 (0.43) | 0.014 (1.03) | −0.025 (−1.60) |
| relative | renewable_capture | 4 | 7160 | −0.012 (−0.93) | 0.012 (0.82) | −0.005 (−0.43) | −0.018 (−1.46) | 0.003 (0.18) |
| relative | control_network | 7 | 12553 | 0.021 (1.44) | 0.011 (0.85) | −0.004 (−0.29) | −0.012 (−1.01) | −0.010 (−0.71) |
| relative | margin_earners | 13 | 24496 | −0.008 (−0.98) | −0.003 (−0.29) | −0.004 (−0.47) | 0.006 (0.73) | −0.006 (−0.72) |

## 4. Gepoolte Korrelation - Signal ΔM (dod), Periode 2017-2019

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 2599 | −0.078 (−2.50*) | −0.003 (−0.11) | 0.065 (2.25*) | −0.061 (−2.09*) | −0.038 (−1.29) |
| raw | coal_generator | 3 | 1774 | 0.002 (0.08) | −0.022 (−0.84) | 0.003 (0.13) | −0.019 (−0.56) | −0.018 (−0.67) |
| raw | renewable_capture | 4 | 1722 | −0.030 (−1.34) | −0.011 (−0.32) | 0.036 (1.41) | −0.043 (−1.68) | −0.007 (−0.25) |
| raw | control_network | 7 | 3035 | −0.059 (−1.97*) | 0.018 (0.62) | −0.007 (−0.27) | −0.053 (−2.36*) | −0.041 (−1.57) |
| raw | margin_earners | 13 | 6092 | −0.041 (−2.06*) | −0.011 (−0.47) | 0.039 (2.05*) | −0.044 (−1.97*) | −0.024 (−1.21) |
| relative | gas_generator | 6 | 2599 | −0.000 (−0.00) | −0.015 (−0.55) | 0.012 (0.47) | −0.024 (−0.92) | 0.012 (0.45) |
| relative | coal_generator | 3 | 1774 | −0.004 (−0.17) | −0.034 (−1.36) | −0.035 (−1.49) | −0.020 (−0.65) | −0.006 (−0.24) |
| relative | renewable_capture | 4 | 1722 | 0.009 (0.35) | −0.013 (−0.43) | 0.008 (0.29) | −0.028 (−1.01) | 0.012 (0.42) |
| relative | control_network | 7 | 3035 | 0.029 (1.20) | 0.012 (0.48) | −0.057 (−2.56*) | −0.009 (−0.36) | −0.008 (−0.35) |
| relative | margin_earners | 13 | 6092 | 0.001 (0.07) | −0.020 (−1.11) | −0.003 (−0.14) | −0.024 (−1.20) | 0.007 (0.37) |

## 4. Gepoolte Korrelation - Signal ΔM (dod), Periode 2020-2026

Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.

| Rendite | Gruppe | Links | Beob. | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| raw | gas_generator | 6 | 8163 | −0.014 (−0.77) | −0.040 (−1.93) | −0.034 (−2.00*) | 0.014 (0.60) | −0.007 (−0.39) |
| raw | coal_generator | 3 | 3615 | −0.018 (−0.74) | −0.006 (−0.18) | −0.005 (−0.24) | 0.016 (0.88) | −0.021 (−1.06) |
| raw | renewable_capture | 4 | 5438 | −0.012 (−0.74) | −0.007 (−0.37) | −0.026 (−1.61) | −0.011 (−0.68) | −0.002 (−0.12) |
| raw | control_network | 7 | 9518 | 0.019 (1.04) | −0.032 (−1.95) | −0.024 (−1.22) | −0.002 (−0.09) | −0.022 (−1.53) |
| raw | margin_earners | 13 | 17216 | −0.014 (−0.95) | −0.022 (−1.23) | −0.025 (−1.77) | 0.006 (0.39) | −0.008 (−0.67) |
| relative | gas_generator | 6 | 8163 | −0.011 (−0.83) | −0.021 (−1.54) | −0.012 (−0.84) | 0.021 (1.58) | 0.000 (0.03) |
| relative | coal_generator | 3 | 3615 | 0.001 (0.06) | 0.007 (0.24) | 0.005 (0.24) | 0.023 (1.23) | −0.031 (−1.54) |
| relative | renewable_capture | 4 | 5438 | −0.014 (−0.96) | 0.015 (0.85) | −0.007 (−0.50) | −0.020 (−1.36) | 0.003 (0.18) |
| relative | control_network | 7 | 9518 | 0.022 (1.34) | 0.011 (0.77) | 0.001 (0.05) | −0.013 (−0.98) | −0.009 (−0.63) |
| relative | margin_earners | 13 | 17216 | −0.010 (−0.93) | −0.004 (−0.31) | −0.007 (−0.66) | 0.008 (0.92) | −0.005 (−0.62) |

## 5. Je Link - Pearson r, z20, Rohrenditen

* HAC-p < 0.05 (** < 0.01, *** < 0.001); † = hält Benjamini-Hochberg (q = 5 %) in seiner Familie (Lags 1-3 bzw. −1/0).

| Link | Reihe | Rolle | n | Lag -1 | Lag +0 | Lag +1 | Lag +2 | Lag +3 |
|---|---|---|---|---|---|---|---|---|
| RWE.DE|css | css:DE_LU | gas_generator | 1778 | −0.015 | −0.008 | −0.003 | −0.009 | −0.004 |
| ENGI.PA|css | css:FR | gas_generator | 1780 | −0.047 | −0.023 | −0.008 | −0.008 | −0.032 |
| ENEL.MI|css | css:IT_NORD | gas_generator | 1776 | −0.004 | −0.023 | −0.005 | −0.006 | −0.041 |
| IBE.MC|css | css:ES | gas_generator | 1780 | −0.048 | −0.001 | 0.013 | 0.023 | 0.002 |
| NTGY.MC|css | css:ES | gas_generator | 1780 | −0.033 | −0.000 | 0.025 | 0.034 | 0.004 |
| ELE.MC|css | css:ES | gas_generator | 1780 | −0.047 | 0.008 | 0.012 | 0.043 | 0.018 |
| RWE.DE|cds | cds:DE_LU | coal_generator | 2164 | −0.002 | 0.002 | −0.014 | −0.019 | 0.007 |
| FORTUM.HE|cds | cds:FI | coal_generator | 2147 | 0.020 | −0.006 | 0.023 | −0.003 | −0.022 |
| EVN.VI|cds | cds:AT | coal_generator | 2141 | −0.016 | −0.029 | −0.040 | 0.009 | −0.011 |
| VER.VI|css | css:AT | renewable_capture | 1768 | −0.035 | −0.004 | −0.021 | −0.023 | −0.016 |
| EDPR.LS|css | css:ES | renewable_capture | 1780 | −0.008 | 0.022 | 0.018 | 0.025 | −0.006 |
| ERG.MI|css | css:IT_SUD | renewable_capture | 1776 | −0.006 | −0.026 | 0.023 | 0.049* | 0.006 |
| SLR.MC|css | css:ES | renewable_capture | 1780 | −0.013 | 0.040 | 0.015 | 0.010 | 0.015 |
| TRN.MI|css | css:IT_NORD | control_network | 1776 | −0.003 | −0.007 | −0.020 | −0.015 | −0.019 |
| SRG.MI|css | css:IT_NORD | control_network | 1776 | −0.005 | −0.018 | −0.018 | −0.024 | −0.046* |
| RED.MC|css | css:ES | control_network | 1780 | −0.037 | 0.001 | −0.005 | 0.004 | −0.001 |
| ENG.MC|css | css:ES | control_network | 1780 | −0.037 | −0.015 | 0.006 | −0.010 | −0.004 |
| ELI.BR|css | css:BE | control_network | 1780 | 0.010 | −0.014 | −0.023 | −0.009 | −0.003 |
| RENE.LS|css | css:PT | control_network | 1780 | −0.003 | 0.020 | 0.029 | 0.015 | −0.003 |
| IG.MI|css | css:IT_NORD | control_network | 1776 | 0.001 | −0.029 | −0.042 | −0.020 | −0.039 |

### 5.1 Multiple Testing je Familie

| Signal | Rendite | Familie | Tests | nominal p < 0.05 | erwartet unter H0 | BH-signifikant | kleinstes BH-p |
|---|---|---|---|---|---|---|---|
| dod | raw | diagnostic | 40 | 7 | 2.0 | 0 | 0.090 |
| dod | raw | hypothesis | 60 | 5 | 3.0 | 0 | 0.094 |
| dod | relative | diagnostic | 40 | 4 | 2.0 | 0 | 0.484 |
| dod | relative | hypothesis | 60 | 3 | 3.0 | 0 | 0.166 |
| z20 | raw | diagnostic | 40 | 0 | 2.0 | 0 | 0.676 |
| z20 | raw | hypothesis | 60 | 2 | 3.0 | 0 | 0.743 |
| z20 | relative | diagnostic | 40 | 1 | 2.0 | 0 | 0.997 |
| z20 | relative | hypothesis | 60 | 3 | 3.0 | 0 | 0.521 |

## 6. Event-Study - market_model (Perzentile 80%/20%)

Zelle: CAAR (t, Anzahl Ereignisdaten), datum-geclustert; ‡ = BH-signifikant über die Gruppentests des Modells.

| Ereignis | Gruppe | Link-Events | [-1,+5] | [-1,-1] | [0,0] | [0,+1] | [+1,+5] |
|---|---|---|---|---|---|---|---|
| expansion | gas_generator | 583 | +0.17 % (t 1.34, 308) | +0.08 % (t 1.53, 308) | +0.02 % (t 0.46, 308) | +0.04 % (t 0.56, 308) | +0.07 % (t 0.58, 308) |
| expansion | coal_generator | 385 | +0.20 % (t 1.06, 280) | +0.16 % (t 1.66, 280) | −0.10 % (t −1.23, 275) | −0.11 % (t −0.95, 280) | +0.15 % (t 0.90, 280) |
| expansion | renewable_capture | 387 | −0.04 % (t −0.13, 263) | +0.05 % (t 0.50, 261) | +0.11 % (t 0.98, 262) | −0.15 % (t −1.03, 263) | −0.19 % (t −0.86, 263) |
| expansion | control_network | 684 | −0.11 % (t −0.82, 269) | +0.01 % (t 0.29, 269) | −0.02 % (t −0.34, 269) | +0.01 % (t 0.06, 269) | −0.10 % (t −0.88, 269) |
| expansion | margin_earners | 1355 | +0.16 % (t 1.32, 554) | +0.11 % (t 1.97*, 554) | +0.00 % (t 0.08, 552) | −0.04 % (t −0.59, 554) | +0.05 % (t 0.50, 554) |
| collapse | gas_generator | 653 | +0.19 % (t 1.28, 350) | −0.03 % (t −0.56, 349) | −0.04 % (t −0.81, 350) | +0.02 % (t 0.27, 350) | +0.26 % (t 2.04*, 350) |
| collapse | coal_generator | 392 | −0.16 % (t −0.67, 289) | −0.06 % (t −0.70, 289) | −0.19 % (t −1.85, 287) | −0.18 % (t −1.40, 289) | +0.08 % (t 0.39, 289) |
| collapse | renewable_capture | 437 | −0.52 % (t −2.21*, 293) | +0.13 % (t 1.06, 293) | −0.02 % (t −0.19, 293) | −0.14 % (t −0.98, 293) | −0.64 % (t −3.00**, 293) |
| collapse | control_network | 738 | −0.06 % (t −0.36, 286) | −0.03 % (t −0.42, 285) | −0.07 % (t −1.29, 286) | +0.00 % (t 0.03, 286) | +0.04 % (t 0.29, 286) |
| collapse | margin_earners | 1482 | −0.09 % (t −0.70, 612) | −0.02 % (t −0.41, 611) | −0.07 % (t −1.28, 611) | −0.06 % (t −0.92, 612) | −0.00 % (t −0.01, 612) |

## 6. Event-Study - constant_mean (Perzentile 80%/20%)

Zelle: CAAR (t, Anzahl Ereignisdaten), datum-geclustert; ‡ = BH-signifikant über die Gruppentests des Modells.

| Ereignis | Gruppe | Link-Events | [-1,+5] | [-1,-1] | [0,0] | [0,+1] | [+1,+5] |
|---|---|---|---|---|---|---|---|
| expansion | gas_generator | 583 | +0.30 % (t 1.59, 308) | +0.07 % (t 0.96, 308) | +0.05 % (t 0.75, 308) | +0.11 % (t 0.98, 308) | +0.18 % (t 1.10, 308) |
| expansion | coal_generator | 385 | +0.17 % (t 0.69, 280) | +0.13 % (t 1.22, 280) | −0.09 % (t −0.88, 275) | −0.06 % (t −0.44, 280) | +0.12 % (t 0.63, 280) |
| expansion | renewable_capture | 387 | −0.17 % (t −0.53, 263) | −0.01 % (t −0.11, 261) | +0.13 % (t 1.04, 262) | −0.17 % (t −0.93, 263) | −0.29 % (t −1.09, 263) |
| expansion | control_network | 684 | +0.05 % (t 0.27, 269) | +0.02 % (t 0.26, 269) | +0.00 % (t 0.03, 269) | +0.05 % (t 0.47, 269) | +0.03 % (t 0.18, 269) |
| expansion | margin_earners | 1355 | +0.13 % (t 0.81, 554) | +0.10 % (t 1.41, 554) | +0.02 % (t 0.37, 552) | −0.02 % (t −0.18, 554) | +0.01 % (t 0.10, 554) |
| collapse | gas_generator | 653 | −0.04 % (t −0.18, 350) | −0.08 % (t −0.92, 349) | −0.15 % (t −1.60, 350) | −0.14 % (t −1.12, 350) | +0.19 % (t 0.96, 350) |
| collapse | coal_generator | 392 | −0.21 % (t −0.70, 289) | −0.09 % (t −0.90, 289) | −0.28 % (t −2.20*, 287) | −0.30 % (t −1.89, 289) | +0.16 % (t 0.64, 289) |
| collapse | renewable_capture | 437 | −0.55 % (t −1.86, 293) | +0.15 % (t 1.04, 293) | +0.04 % (t 0.34, 293) | −0.22 % (t −1.24, 293) | −0.74 % (t −2.91**, 293) |
| collapse | control_network | 738 | −0.17 % (t −0.78, 286) | −0.03 % (t −0.42, 285) | −0.16 % (t −1.67, 286) | −0.15 % (t −1.22, 286) | +0.02 % (t 0.10, 286) |
| collapse | margin_earners | 1482 | −0.14 % (t −0.82, 612) | −0.04 % (t −0.58, 611) | −0.09 % (t −1.27, 611) | −0.14 % (t −1.48, 612) | −0.01 % (t −0.06, 612) |

### 6.1 Je Link (Marktmodell)

| Link | Reihe | Ereignis | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|
| EDPR.LS|css | css:ES | collapse | −0.51 % (t −1.21, 108) | +0.01 % (t 0.05, 108) | −0.59 % (t −1.63, 108) |
| EDPR.LS|css | css:ES | expansion | +0.40 % (t 0.84, 97) | +0.12 % (t 0.50, 97) | +0.18 % (t 0.47, 97) |
| ELE.MC|css | css:ES | collapse | −0.11 % (t −0.48, 108) | −0.14 % (t −1.30, 108) | +0.06 % (t 0.28, 108) |
| ELE.MC|css | css:ES | expansion | +0.15 % (t 0.55, 97) | +0.10 % (t 0.96, 97) | +0.07 % (t 0.31, 97) |
| ELI.BR|css | css:BE | collapse | −0.02 % (t −0.05, 111) | −0.17 % (t −1.31, 111) | −0.04 % (t −0.12, 111) |
| ELI.BR|css | css:BE | expansion | −0.26 % (t −0.79, 99) | −0.06 % (t −0.37, 99) | −0.10 % (t −0.35, 99) |
| ENEL.MI|css | css:IT_NORD | collapse | +0.12 % (t 0.44, 102) | −0.01 % (t −0.06, 102) | +0.30 % (t 1.18, 102) |
| ENEL.MI|css | css:IT_NORD | expansion | +0.13 % (t 0.53, 96) | −0.04 % (t −0.43, 96) | −0.02 % (t −0.08, 96) |
| ENG.MC|css | css:ES | collapse | +0.22 % (t 0.71, 108) | −0.05 % (t −0.51, 108) | +0.34 % (t 1.17, 108) |
| ENG.MC|css | css:ES | expansion | −0.15 % (t −0.48, 97) | +0.10 % (t 0.75, 97) | −0.25 % (t −0.89, 97) |
| ENGI.PA|css | css:FR | collapse | +0.39 % (t 1.25, 113) | +0.07 % (t 0.65, 113) | +0.21 % (t 0.78, 113) |
| ENGI.PA|css | css:FR | expansion | −0.00 % (t −0.01, 99) | −0.15 % (t −1.22, 99) | +0.18 % (t 0.56, 99) |
| ERG.MI|css | css:IT_SUD | collapse | −0.42 % (t −1.32, 108) | +0.25 % (t 1.68, 108) | −0.60 % (t −2.25*, 108) |
| ERG.MI|css | css:IT_SUD | expansion | +0.21 % (t 0.61, 103) | −0.02 % (t −0.15, 103) | +0.15 % (t 0.54, 103) |
| EVN.VI|cds | cds:AT | collapse | −0.14 % (t −0.44, 127) | −0.13 % (t −0.98, 123) | −0.02 % (t −0.09, 127) |
| EVN.VI|cds | cds:AT | expansion | −0.26 % (t −0.82, 128) | −0.17 % (t −1.33, 122) | −0.17 % (t −0.64, 128) |
| FORTUM.HE|cds | cds:FI | collapse | −0.34 % (t −0.75, 139) | −0.21 % (t −1.07, 137) | −0.01 % (t −0.02, 139) |
| FORTUM.HE|cds | cds:FI | expansion | +0.54 % (t 1.86, 128) | −0.01 % (t −0.09, 126) | +0.34 % (t 1.27, 128) |
| IBE.MC|css | css:ES | collapse | +0.20 % (t 0.96, 108) | −0.10 % (t −1.18, 108) | +0.31 % (t 1.66, 108) |
| IBE.MC|css | css:ES | expansion | −0.03 % (t −0.14, 97) | +0.10 % (t 1.06, 97) | −0.06 % (t −0.32, 97) |
| IG.MI|css | css:IT_NORD | collapse | −0.06 % (t −0.22, 102) | −0.03 % (t −0.30, 102) | +0.19 % (t 0.88, 102) |
| IG.MI|css | css:IT_NORD | expansion | −0.09 % (t −0.34, 96) | +0.00 % (t 0.01, 96) | −0.07 % (t −0.35, 96) |
| NTGY.MC|css | css:ES | collapse | +0.32 % (t 0.88, 108) | −0.12 % (t −1.02, 108) | +0.46 % (t 1.54, 108) |
| NTGY.MC|css | css:ES | expansion | +0.02 % (t 0.05, 97) | +0.24 % (t 2.29*, 97) | −0.23 % (t −0.80, 97) |
| RED.MC|css | css:ES | collapse | +0.09 % (t 0.36, 108) | −0.01 % (t −0.07, 108) | +0.03 % (t 0.13, 108) |
| RED.MC|css | css:ES | expansion | −0.17 % (t −0.73, 97) | +0.04 % (t 0.36, 97) | −0.16 % (t −0.77, 97) |
| RENE.LS|css | css:PT | collapse | −0.21 % (t −0.88, 105) | −0.20 % (t −2.22*, 105) | +0.10 % (t 0.49, 105) |
| RENE.LS|css | css:PT | expansion | +0.09 % (t 0.46, 103) | +0.00 % (t 0.04, 103) | −0.07 % (t −0.37, 103) |
| RWE.DE|cds | cds:DE_LU | collapse | −0.05 % (t −0.15, 126) | −0.02 % (t −0.23, 125) | −0.08 % (t −0.30, 126) |
| RWE.DE|cds | cds:DE_LU | expansion | +0.49 % (t 1.27, 129) | −0.23 % (t −1.69, 125) | +0.51 % (t 1.55, 129) |
| RWE.DE|css | css:DE_LU | collapse | +0.07 % (t 0.22, 114) | −0.06 % (t −0.63, 114) | +0.20 % (t 0.78, 114) |
| RWE.DE|css | css:DE_LU | expansion | +0.21 % (t 0.70, 97) | −0.13 % (t −0.93, 95) | +0.17 % (t 0.69, 97) |
| SLR.MC|css | css:ES | collapse | −1.21 % (t −1.82, 108) | +0.04 % (t 0.15, 108) | −0.77 % (t −1.37, 108) |
| SLR.MC|css | css:ES | expansion | +0.50 % (t 0.60, 97) | +0.63 % (t 2.05*, 97) | +0.46 % (t 0.76, 97) |
| SRG.MI|css | css:IT_NORD | collapse | +0.02 % (t 0.06, 102) | +0.11 % (t 1.01, 102) | +0.10 % (t 0.33, 102) |
| SRG.MI|css | css:IT_NORD | expansion | +0.09 % (t 0.45, 96) | +0.03 % (t 0.30, 96) | +0.01 % (t 0.06, 96) |
| TRN.MI|css | css:IT_NORD | collapse | +0.11 % (t 0.34, 102) | +0.15 % (t 1.89, 102) | +0.23 % (t 0.86, 102) |
| TRN.MI|css | css:IT_NORD | expansion | +0.04 % (t 0.17, 96) | −0.04 % (t −0.44, 96) | +0.01 % (t 0.05, 96) |
| VER.VI|css | css:AT | collapse | −0.03 % (t −0.09, 113) | −0.20 % (t −0.99, 113) | −0.46 % (t −1.19, 113) |
| VER.VI|css | css:AT | expansion | −0.74 % (t −1.66, 90) | −0.12 % (t −0.69, 89) | −0.98 % (t −2.35*, 90) |

### 6.2 Kontrast Margenverdiener − regulierte Netze (gleiche Reihe, gleiches Ereignis)

| Modell | Ereignis | Fenster | Reihen | Ereignisse | Differenz | t | p |
|---|---|---|---|---|---|---|---|
| constant_mean | collapse | [-1,+5] | css:ES,css:IT_NORD | 193 | −0.12 % | −0.54 | 0.587 |
| constant_mean | collapse | [-1,-1] | css:ES,css:IT_NORD | 192 | −0.01 % | −0.08 | 0.935 |
| constant_mean | collapse | [0,0] | css:ES,css:IT_NORD | 193 | −0.03 % | −0.33 | 0.744 |
| constant_mean | collapse | [0,+1] | css:ES,css:IT_NORD | 193 | −0.07 % | −0.65 | 0.520 |
| constant_mean | collapse | [+1,+5] | css:ES,css:IT_NORD | 193 | −0.09 % | −0.47 | 0.638 |
| constant_mean | expansion | [-1,+5] | css:ES,css:IT_NORD | 185 | +0.18 % | 0.94 | 0.349 |
| constant_mean | expansion | [-1,-1] | css:ES,css:IT_NORD | 185 | −0.00 % | −0.01 | 0.996 |
| constant_mean | expansion | [0,0] | css:ES,css:IT_NORD | 185 | +0.05 % | 0.66 | 0.508 |
| constant_mean | expansion | [0,+1] | css:ES,css:IT_NORD | 185 | −0.00 % | −0.01 | 0.992 |
| constant_mean | expansion | [+1,+5] | css:ES,css:IT_NORD | 185 | +0.13 % | 0.81 | 0.420 |
| market_model | collapse | [-1,+5] | css:ES,css:IT_NORD | 193 | −0.14 % | −0.62 | 0.538 |
| market_model | collapse | [-1,-1] | css:ES,css:IT_NORD | 192 | −0.03 % | −0.29 | 0.774 |
| market_model | collapse | [0,0] | css:ES,css:IT_NORD | 193 | −0.05 % | −0.66 | 0.509 |
| market_model | collapse | [0,+1] | css:ES,css:IT_NORD | 193 | −0.09 % | −0.82 | 0.414 |
| market_model | collapse | [+1,+5] | css:ES,css:IT_NORD | 193 | −0.06 % | −0.33 | 0.745 |
| market_model | expansion | [-1,+5] | css:ES,css:IT_NORD | 185 | +0.25 % | 1.34 | 0.183 |
| market_model | expansion | [-1,-1] | css:ES,css:IT_NORD | 185 | +0.02 % | 0.29 | 0.770 |
| market_model | expansion | [0,0] | css:ES,css:IT_NORD | 185 | +0.08 % | 1.11 | 0.269 |
| market_model | expansion | [0,+1] | css:ES,css:IT_NORD | 185 | +0.02 % | 0.21 | 0.833 |
| market_model | expansion | [+1,+5] | css:ES,css:IT_NORD | 185 | +0.15 % | 0.91 | 0.362 |

### 6.3 Teilperioden (Marktmodell)

| period | Ereignis | Gruppe | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|
| 2017-2019 | collapse | coal_generator | +0.24 % (t 0.73, 76) | −0.04 % (t −0.31, 76) | +0.23 % (t 0.84, 76) |
| 2017-2019 | collapse | control_network | +0.36 % (t 1.08, 53) | −0.06 % (t −0.45, 53) | +0.30 % (t 1.01, 53) |
| 2017-2019 | collapse | gas_generator | −0.20 % (t −0.62, 64) | −0.15 % (t −1.46, 64) | +0.10 % (t 0.33, 64) |
| 2017-2019 | collapse | margin_earners | −0.06 % (t −0.25, 135) | −0.00 % (t −0.00, 135) | −0.01 % (t −0.06, 135) |
| 2017-2019 | collapse | renewable_capture | −0.82 % (t −1.32, 47) | +0.35 % (t 1.49, 47) | −0.98 % (t −2.20*, 47) |
| 2017-2019 | expansion | coal_generator | −0.18 % (t −0.56, 87) | −0.17 % (t −1.23, 85) | +0.00 % (t 0.01, 87) |
| 2017-2019 | expansion | control_network | +0.07 % (t 0.26, 57) | +0.18 % (t 1.57, 57) | −0.23 % (t −0.95, 57) |
| 2017-2019 | expansion | gas_generator | +0.62 % (t 2.14*, 60) | +0.07 % (t 0.69, 60) | +0.29 % (t 1.14, 60) |
| 2017-2019 | expansion | margin_earners | −0.09 % (t −0.39, 138) | −0.12 % (t −1.12, 137) | +0.04 % (t 0.25, 138) |
| 2017-2019 | expansion | renewable_capture | −0.79 % (t −1.63, 52) | −0.18 % (t −0.72, 51) | −0.40 % (t −0.96, 52) |
| 2020-2026 | collapse | coal_generator | −0.31 % (t −0.95, 187) | −0.16 % (t −1.24, 185) | −0.02 % (t −0.05, 187) |
| 2020-2026 | collapse | control_network | −0.16 % (t −0.80, 233) | −0.08 % (t −1.21, 233) | −0.02 % (t −0.13, 233) |
| 2020-2026 | collapse | gas_generator | +0.27 % (t 1.69, 286) | −0.02 % (t −0.30, 286) | +0.30 % (t 2.11*, 286) |
| 2020-2026 | collapse | margin_earners | −0.09 % (t −0.58, 451) | −0.05 % (t −0.76, 450) | −0.02 % (t −0.13, 451) |
| 2020-2026 | collapse | renewable_capture | −0.47 % (t −1.82, 246) | −0.09 % (t −0.82, 246) | −0.57 % (t −2.40*, 246) |
| 2020-2026 | expansion | coal_generator | +0.24 % (t 0.99, 175) | −0.08 % (t −0.73, 173) | +0.17 % (t 0.75, 175) |
| 2020-2026 | expansion | control_network | −0.15 % (t −1.06, 212) | −0.08 % (t −0.99, 212) | −0.06 % (t −0.49, 212) |
| 2020-2026 | expansion | gas_generator | +0.07 % (t 0.45, 248) | +0.01 % (t 0.21, 248) | +0.01 % (t 0.10, 248) |
| 2020-2026 | expansion | margin_earners | +0.18 % (t 1.23, 398) | +0.05 % (t 0.81, 398) | +0.03 % (t 0.20, 398) |
| 2020-2026 | expansion | renewable_capture | +0.15 % (t 0.45, 211) | +0.18 % (t 1.47, 211) | −0.14 % (t −0.54, 211) |

### 6.4 Sensitivität der Perzentile (Marktmodell)

| quantiles | Ereignis | Gruppe | [-1,+5] | [0,0] | [+1,+5] |
|---|---|---|---|---|---|
| 0.90/0.10 | collapse | coal_generator | −0.47 % (t −1.74, 223) | −0.03 % (t −0.28, 220) | −0.42 % (t −1.84, 223) |
| 0.90/0.10 | collapse | control_network | −0.04 % (t −0.16, 193) | −0.02 % (t −0.26, 193) | −0.00 % (t −0.01, 193) |
| 0.90/0.10 | collapse | gas_generator | +0.19 % (t 1.07, 235) | −0.01 % (t −0.18, 235) | +0.18 % (t 1.17, 235) |
| 0.90/0.10 | collapse | margin_earners | −0.12 % (t −0.72, 421) | −0.04 % (t −0.65, 418) | −0.08 % (t −0.57, 421) |
| 0.90/0.10 | collapse | renewable_capture | −0.24 % (t −0.78, 187) | −0.02 % (t −0.12, 187) | −0.31 % (t −1.13, 187) |
| 0.90/0.10 | expansion | coal_generator | +0.26 % (t 0.98, 191) | −0.01 % (t −0.13, 190) | +0.34 % (t 1.44, 191) |
| 0.90/0.10 | expansion | control_network | −0.20 % (t −1.21, 197) | −0.02 % (t −0.30, 197) | −0.16 % (t −1.09, 197) |
| 0.90/0.10 | expansion | gas_generator | +0.09 % (t 0.50, 231) | +0.01 % (t 0.08, 231) | +0.13 % (t 0.86, 231) |
| 0.90/0.10 | expansion | margin_earners | +0.16 % (t 0.99, 390) | −0.03 % (t −0.47, 389) | +0.17 % (t 1.20, 390) |
| 0.90/0.10 | expansion | renewable_capture | +0.03 % (t 0.08, 193) | +0.05 % (t 0.40, 193) | −0.06 % (t −0.21, 193) |
| 0.95/0.05 | collapse | coal_generator | −0.36 % (t −1.11, 135) | +0.04 % (t 0.30, 133) | −0.24 % (t −0.85, 135) |
| 0.95/0.05 | collapse | control_network | −0.04 % (t −0.14, 133) | +0.05 % (t 0.54, 133) | +0.01 % (t 0.06, 133) |
| 0.95/0.05 | collapse | gas_generator | +0.09 % (t 0.40, 152) | +0.13 % (t 1.78, 152) | −0.02 % (t −0.10, 152) |
| 0.95/0.05 | collapse | margin_earners | −0.01 % (t −0.05, 281) | +0.08 % (t 0.99, 279) | −0.10 % (t −0.53, 281) |
| 0.95/0.05 | collapse | renewable_capture | +0.31 % (t 0.81, 125) | −0.02 % (t −0.09, 125) | +0.17 % (t 0.53, 125) |
| 0.95/0.05 | expansion | coal_generator | +0.29 % (t 0.93, 128) | −0.11 % (t −0.82, 127) | +0.18 % (t 0.61, 128) |
| 0.95/0.05 | expansion | control_network | −0.35 % (t −1.55, 134) | −0.04 % (t −0.45, 134) | −0.28 % (t −1.49, 134) |
| 0.95/0.05 | expansion | gas_generator | +0.26 % (t 1.27, 151) | −0.01 % (t −0.16, 151) | +0.23 % (t 1.17, 151) |
| 0.95/0.05 | expansion | margin_earners | +0.33 % (t 1.79, 266) | −0.06 % (t −0.75, 265) | +0.25 % (t 1.56, 266) |
| 0.95/0.05 | expansion | renewable_capture | +0.09 % (t 0.25, 131) | −0.02 % (t −0.14, 131) | +0.26 % (t 0.86, 131) |

## 7. Multiple Testing

| Familie | Tests |
|---|---|
| cross_correlation_hypothesis_lags | 240 |
| cross_correlation_diagnostic_lags | 160 |
| pooled_correlation | 300 |
| event_study_groups | 100 |
| event_study_links | 120 |
| event_study_contrast_subperiod_sensitivity | 140 |
| total | 1060 |

## 8. Grenzen (ex ante bekannt)

- **Gas erst ab 23.10.2017:** keine frei verfügbare EUR-Tagesreihe für TTF vor `TTF=F` gefunden (EGSI/ICE Endex nur kostenpflichtig) - CSS 2014-2017 fehlt (NaN, keine Ersatzwerte); CDS läuft ab 2015, endet aber mit `MTF=F` am 26.12.2025.
- **Front-Month statt Spot:** TTF und API2 sind Monatsfutures (Roll-Sprünge, Winter-/Sommerprämie); die Marge ist die eines Terminhedges, nicht die exakte Tagesmarge. EUA (SendeCO2) liegt 2023-2026 im Median ≈ 2 % unter ICAP (Dezember-Future) - Spot vs. Future.
- **Kohle in USD notiert:** API2 wird über den EZB-Referenzkurs desselben Tages in EUR umgerechnet (explizit, kein USD-ETF); Braunkohle (RWE, EVN historisch) hat keinen Marktpreis - CDS ist ein Steinkohle-Proxy.
- **Regulierung:** Iberischer Gaspreisdeckel (06/2022-12/2023) senkt den ES/PT-Strompreis bei unverändertem TTF → ES-CSS 2022/23 stark negativ, ohne dass Gaskraftwerke diese Marge real trugen (Ausgleichszahlung).
- **Hedging:** Versorger verkaufen Erzeugung 1-3 Jahre auf Termin; die Spot-Marge wirkt nur auf den ungesicherten Anteil. Primärzone je Titel (Mehrzonen-Exposition verdünnt).
- **Kalender/Kurse:** wie Preisstudie (Freitage ohne Signal, Tagesschlusskurse ohne Intraday-Stempel); 2020-2026 ist für den EUR-Sleeve als Holdout verbraucht.

## 9. Reproduktion

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.commodity_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.analysis.clean_spark_spread
docker compose --profile research run --rm bot-research python3 -m src.analysis.css_lead_lag_analysis
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_clean_spark_spread.py
```
