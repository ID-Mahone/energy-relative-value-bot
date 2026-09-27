# Frontier 1: Intraday Post-Auction Impulse (13:00-17:30 CET)

Erzeugt 2026-09-27T18:44:55+00:00 von `src/analysis/intraday_auction_impulse.py` · Code-Commit `9abe9bd25a` · Spezifikation `intraday-v1-2026-09-27` (SHA-256 `cfe622f339e882b3`) · Intraday-Stand `2026-09-27` · SHA-256 je Datei in der JSON.

**Explorative Dev-Messung, kein DSR-Trial:** das 1h-Fenster (2024-09-30 → 2026-09-24) liegt im verbrauchten Holdout des EUR-Sleeves (§4d). Spezifikation vor dem ersten Lauf auf echten Renditen committet (blind); `data/dsr_trial_log.json` unverändert, DSR bei N = 6 nur informativ. Tabellen generiert (`data/fundamental/intraday_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (27.09.2026, von Hand)

**Kurzfassung: kein Post-Auction-Impuls - weder brutto noch netto.** Extreme Day-Ahead-Auktionen (±20 % gegen MA10,
publiziert 13:00) lösen in den 8 Kern-Erzeugern zwischen 13:00 und 17:30 (und bis zum nächsten Open) keine gerichtete
Drift aus. Alle vier vorab registrierten Varianten (E1/E2 × Exit A/B) verfehlen **alle vier** Urteilsbedingungen.
Einziger Lauf auf echten Renditen: Code-Commit `9abe9bd` (Vorab-Registrierung, Spezifikation `cfe622f339e8…`
unverändert), Intraday-Stand 2026-09-27 18:16 UTC, 3 165 Titel-Signaltage (30.09.2024 → 24.09.2026), 1 503 Ereignisse
(795 Spikes, 708 Drops) an 387 Signaltagen.

**1. Primärtest E1 (13:00-Open) → Exit A (offizieller Schluss 17:30), signiert.**
- Brutto **−1.4 bps je Trade** (Mittel je Signaltag −0.04 bps, Newey-West-t −0.01; Wilcoxon p 0.93; Trefferquote 48.0 %).
  95 %-Intervall des Tagesmittels **[−6.1, +6.1] bps** - die Rundreise kostet 45 bps (35 bps Spread + 10 bps
  Kommission). Das ist keine Unterpower: jeder Effekt, der die Kosten decken könnte, liegt weit außerhalb des Intervalls;
  schon die Kommission allein (10 bps) liegt darüber.
- Spikes (long) +4.0 bps (t 0.86), Drops (short) −7.5 bps (t 0.10) - bei Preiseinbrüchen steigen die Aktien nach
  13:00 eher (falsches Vorzeichen). Teilperioden: stündliche MTU −3.3 bps, 15-min-MTU +0.4 bps.
- Netto (Primärkosten) **−46.4 bps je Trade** (t −14.5); selbst ohne jeden Spread (nur Kommission) −11.4 bps (t −3.2).
  Strategie-Sicht (informativ): Sharpe −10.2 (EDGE-Kosten −3.4), Σ −34 886 EUR auf 1 503 Trades à 5 000 EUR; PSR und
  DSR (N = 6) 0.000.

**2. Intraday-Pfad und Placebo (signiert, bps).**
- E1 → 14:00 / 15:00 / 16:00 / 17:30: −1.8 / −2.0 / −0.7 / −1.4 - flach über den ganzen Nachmittag; Marktmodell-
  Überrenditen gleich (−2.1 / −1.7 / +0.9 / −1.1; einziger nominaler Wert E1 → 14:00 t −2.11, 2 bps, falsches
  Vorzeichen).
- Publikationsstunde 12:00 → 13:00: −1.9 bps (t −1.47) - der 13:00-Einstieg verpasst keine Reaktion zwischen ≈ 12:42 und
  13:00. Placebo 09:00 → 12:00: −8.9 bps (t −1.17), Drops −15.1 bps (t −1.76): vormittags laufen die Kurse an
  Drop-Tagen eher hoch - nicht signifikant, kein Antizipationsmuster in Handelsrichtung.
- Kontrolle Ereignis- minus Nicht-Ereignistage (unsigniert): alle 12 Differenzen |t| ≤ 1.0.
- Exit B (über Nacht bis T+1 09:00): −3.7 bps brutto (t −0.91), Drops −14.8 bps; netto −61 bps (Spread, Kommission und
  im Mittel 12 bps FTT auf das Kaufbein).

**3. Einzeltitel und Teilgruppen.**
- **0 von 14 Titel-Tests BH-signifikant** (kleinstes p_BH 0.20; ENEL.MI mit 9/5 Ereignissen ohne Test - IT_NORD bewegt
  sich kaum). Nominal nur IBE.MC Drops −13.9 bps (t −2.34) und ELE.MC Drops −14.9 bps (t −2.20) - beide mit
  **falschem** Vorzeichen (iberische Versorger steigen nach einem Preiseinbruch).
- Größte Punktschätzungen in Handelsrichtung: 15-min-MTU-Ära, Spikes, E2 → 17:30 +15.7 bps (t 2.23) und E2 → T+1
  +20.5 bps (t 2.03) - nominal, zwei von 300 Zellen; in derselben Periode Drops −9.6 / −15.9 bps (falsches Vorzeichen),
  und beide liegen unter Spread + Kommission (+ FTT über Nacht).
- Schwellen ±10 % / ±30 %: gleiches Bild (brutto −1.7 / −1.9 bps). FORTUM.HE (FI) ist an 83 % seiner Signaltage ein
  Ereignis (±20 % ist für die Nordics-Zone kein Extrem) - die Ergebnisse hängen daran nicht (FI Spikes +2.2, Drops −7.6 bps).

**4. Ökonomische Lesart (Senior-Quant).**
- Der Day-Ahead-Print ist für die Aktie keine Nachricht: Er ist zu großen Teilen aus Terminkurven, Wetter- und
  Gasprognosen vor 12:00 vorhersagbar (ein ±20 %-Ausschlag gegen den MA10 ist keine Überraschung gegenüber der
  Markterwartung), und integrierte Erzeuger hedgen ihre Erzeugung 1-3 Jahre im Voraus - ein einzelner Liefertag ist
  ≈ 1/365 des Jahresvolumens und bewegt den Unternehmenswert nicht messbar. Der Befund deckt sich mit der Tagesstudie
  (§4g: Tag-0-Reaktion ≤ 0.07 %, Placebo so stark wie Lag 0).
- Execution Reality: EDGE (2024) auf den 1h-Bars schätzt für die liquiden Titel nur **2.4-4.6 bps** Spread (VER.VI
  13.4 bps) - deutlich unter der Projektreferenz 30-40 bps. Am Urteil ändert das nichts (netto mit EDGE −15.7 bps,
  t −4.6; ohne Spread −11.4 bps), es ist aber ein Befund für die Kostenkalibrierung jeder künftigen Intraday-Stufe
  (§4e, Stage-6-Hürde) - dort mit echten Quote-Daten statt Bar-Schätzern zu prüfen, nicht als Anlass für eine
  Wiederholung dieser Studie mit niedrigeren Kosten.

**5. Konsequenz.**
- Frontier 1 („Post-Auction Impulse 13:00-17:30") ist als explorative Dev-Messung **verworfen**; keine Handelsregel,
  kein Veto, kein Trial, `data/dsr_trial_log.json` unverändert. Keine Variante qualifiziert sich für einen
  Forward-Test. Keine Nachkalibrierung (Schwellen, Einstiegszeit, Titelauswahl) auf diesem Material - jede solche
  Variante wäre Datenschürfen auf 2024-2026.
- Die 300 Tests dieses Laufs zählen (mit den 1 076 aus §4g und 1 060 aus §4h) als Vorab-Exploration jeder künftigen
  Registrierung, die Strompreis- oder Auktionsinformation nutzt.
- Verifikation: unabhängige Nachrechnung direkt aus den Parquet-Dateien (eigene Baseload-, MA10-, E1- und
  Exit-Logik): identische 3 165 Signaltage und 1 503 Ereignisse, jeder Trade auf < 1e-8 bps gleich (E1→A, E1→B),
  gepoolte und Titelmittel identisch. Offizielle Tagesbars = Tages-Snapshot `data/daily/2026-09-27` (0.000 bps
  Abweichung Open/Close, alle 8 Titel).
<!-- MANUAL-END -->

## 1. Design (vorab eingefroren)

| Baustein | Festlegung |
|---|---|
| Universum | RWE.DE, IBE.MC, ENGI.PA, ENEL.MI, EDP.LS, FORTUM.HE, ELE.MC, VER.VI (alle Erzeuger); Benchmark ^STOXX50E |
| Signaltag T | Sitzung des Titels, deren nächste Sitzung der nächste Kalendertag ist (Auktion T 13:00 → Liefertag T+1 = Handelstag); Freitage/Vorfeiertage ausgeschlossen |
| Signal | x_T = B(T+1)/MA10 − 1; B = Baseload des CET-Liefertags (vollständige Tage), MA über die 10 Sitzungen vor T+1 (alle vor T−1 13:00 publiziert), MA ≥ 5 EUR/MWh |
| Ereignis | Spike x_T > +20% → long, Drop x_T < −20% → short; Sensitivität ±10%, ±30% |
| Entry | E1 = Open des ersten 1h-Bars ab 13:00 (spätestens 14:00; VER.VI 13:55); E2 = Close dieses Bars |
| Exit | A = offizieller Schluss T (Schlussauktion 17:30); A-last = letzter 1h-Close; B = offizielles Open T+1 (Dividende/Split bereinigt) |
| Placebo | offizielles Open T → letzter 1h-Close bis 12:00 (vor der Publikation, real ≈ 12:42-12:57); Publikationsstunde 12:00 → E1 separat |
| Kosten | Spread 35 bps Round Trip (Band 30-40; EDGE kausal 20 Sitzungen) + Kommission 2 × 2.50 EUR bei 5,000 EUR = 10 bps; FTT nur über Nacht (Kaufbein) |
| Marktmodell | β je Titel und Fenster aus den 60 Sitzungen vor T (≥ 40, [0, 2]) gegen ^STOXX50E |
| Inferenz | Mittel je Signaltag, Newey-West-t (5 Lags), Wilcoxon; je Titel BH q = 5% |
| Urteil | PASS ⇔ gepoolt brutto t ≥ 1.96 und > 0, netto (Primärkosten) > 0, Spikes und Drops je > 0, beide Teilperioden > 0 |

## 2. Stichprobe

| Titel | Zone | Signaltage | Spikes | Drops | x P5 / P50 / P95 | E1 | EDGE Median | FTT über Nacht |
|---|---|---|---|---|---|---|---|---|
| RWE.DE | DE_LU | 396 | 91 | 68 | −36 / +1 / +46 % | 13:00 | 4.6 bps | 0 bps |
| IBE.MC | ES | 398 | 125 | 103 | −66 / +5 / +89 % | 13:00 | 3.2 bps | 20 bps |
| ENGI.PA | FR | 400 | 127 | 112 | −63 / +3 / +101 % | 13:00 | 3.1 bps | 40 bps |
| ENEL.MI | IT_NORD | 395 | 9 | 5 | −13 / +1 / +15 % | 13:00 | 2.4 bps | 20 bps |
| EDP.LS | PT | 395 | 122 | 100 | −69 / +6 / +80 % | 13:00 | 4.0 bps | 0 bps |
| FORTUM.HE | FI | 386 | 142 | 179 | −96 / −14 / +206 % | 13:00 | 4.2 bps | 0 bps |
| ELE.MC | ES | 399 | 125 | 104 | −66 / +5 / +89 % | 13:00 | 4.1 bps | 20 bps |
| VER.VI | AT | 396 | 54 | 37 | −26 / +0 / +38 % | 13:55 | 13.4 bps | 0 bps |

Signaltage 3165, davon Ereignisse 1503 (795 Spikes, 708 Drops) an 387 Signaltagen.

## 3. Urteil je Variante (vorab registriert)

| Variante | brutto (bps, gepoolt) | netto 35 bps + Komm. | Spikes brutto | Drops brutto | Teilperioden brutto | Urteil | verfehlt |
|---|---|---|---|---|---|---|---|
| E1→A | −1.4 (t −0.01, n 1503) | −46.4 (t −14.49***, n 1503) | +4.0 (t 0.86, n 795) | −7.5 (t 0.10, n 708) | −3.3 / +0.4 | ❌ FAIL | gross_significant, net_positive_primary_cost, both_signs_positive, both_subperiods_positive |
| E2→A | +0.5 (t 0.77, n 1503) | −44.5 (t −15.18***, n 1503) | +6.3 (t 1.22, n 795) | −6.0 (t 0.39, n 708) | −2.9 / +4.0 | ❌ FAIL | gross_significant, net_positive_primary_cost, both_signs_positive, both_subperiods_positive |
| E1→B | −3.7 (t −0.91, n 1503) | −61.0 (t −15.48***, n 1503) | +6.1 (t 0.80, n 795) | −14.8 (t −0.58, n 708) | −7.5 / +0.1 | ❌ FAIL | gross_significant, net_positive_primary_cost, both_signs_positive, both_subperiods_positive |
| E2→B | −1.8 (t −0.37, n 1503) | −59.0 (t −16.49***, n 1503) | +8.4 (t 0.99, n 795) | −13.3 (t −0.39, n 708) | −7.1 / +3.6 | ❌ FAIL | gross_significant, net_positive_primary_cost, both_signs_positive, both_subperiods_positive |

## 4. Intraday-Pfad (kumulativ, vorzeichenbereinigt, bps)

Zelle: mittlere signierte Rendite je Trade in bps (t: Newey-West über die Mittel je Signaltag; * p < 0.05, ** < 0.01, *** < 0.001).

### Rohrendite

| Fenster | alle | Spikes (long) | Drops (short) |
|---|---|---|---|
| Placebo 09:00 → 12:00 (vor Publikation) | −8.9 (t −1.17, n 1503) | −3.3 (t 0.78, n 795) | −15.1 (t −1.76, n 708) |
| 12:00 → E1 (Publikationsstunde) | −1.9 (t −1.47, n 1503) | −2.8 (t −0.65, n 795) | −0.9 (t −1.48, n 708) |
| E1 → 14:00 | −1.8 (t −1.93, n 1412) | −2.3 (t −0.87, n 741) | −1.4 (t −0.85, n 671) |
| E1 → 15:00 | −2.0 (t −0.86, n 1503) | −1.5 (t 0.38, n 795) | −2.6 (t −0.41, n 708) |
| E1 → 16:00 | −0.7 (t 0.25, n 1503) | +1.4 (t 0.85, n 795) | −3.1 (t 0.15, n 708) |
| E1 → 17:30 (offizieller Schluss) | −1.4 (t −0.01, n 1503) | +4.0 (t 0.86, n 795) | −7.5 (t 0.10, n 708) |
| E1 → letzter 1h-Close | −1.9 (t −0.08, n 1503) | +4.0 (t 1.20, n 795) | −8.5 (t −0.01, n 708) |
| E1 → T+1 09:00 (offizielles Open) | −3.7 (t −0.91, n 1503) | +6.1 (t 0.80, n 795) | −14.8 (t −0.58, n 708) |

### Marktmodell-Überrendite

| Fenster | alle | Spikes (long) | Drops (short) |
|---|---|---|---|
| Placebo 09:00 → 12:00 (vor Publikation) | −10.0 (t −1.38, n 1347) | −6.5 (t −0.10, n 693) | −13.8 (t −1.24, n 654) |
| 12:00 → E1 (Publikationsstunde) | −1.1 (t −0.39, n 1347) | −2.2 (t −0.59, n 693) | +0.0 (t −0.60, n 654) |
| E1 → 14:00 | −2.1 (t −2.11*, n 1271) | −2.9 (t −1.15, n 651) | −1.3 (t −0.56, n 620) |
| E1 → 15:00 | −1.7 (t −0.82, n 1347) | −1.6 (t 0.15, n 693) | −1.7 (t −0.31, n 654) |
| E1 → 16:00 | +0.9 (t 0.55, n 1347) | +2.7 (t 0.99, n 693) | −1.0 (t 0.35, n 654) |
| E1 → 17:30 (offizieller Schluss) | −1.1 (t −0.15, n 1347) | +5.3 (t 1.03, n 693) | −7.9 (t −0.16, n 654) |
| E1 → letzter 1h-Close | −1.1 (t −0.06, n 1347) | +6.0 (t 1.59, n 693) | −8.5 (t −0.20, n 654) |
| E1 → T+1 09:00 (offizielles Open) | −3.1 (t −0.97, n 1325) | +9.1 (t 0.97, n 685) | −16.2 (t −0.83, n 640) |

## 5. Kosten und Netto-Ergebnis je Trade (bps)

| Szenario | E1→A | E2→A | E1→B | E2→B |
|---|---|---|---|---|
| gross | −1.4 (t −0.01, n 1503) | +0.5 (t 0.77, n 1503) | −3.7 (t −0.91, n 1503) | −1.8 (t −0.37, n 1503) |
| commission+FTT only (break-even spread) | −11.4 (t −3.23**, n 1503) | −9.5 (t −2.77**, n 1503) | −26.0 (t −6.44***, n 1503) | −24.0 (t −6.49***, n 1503) |
| spread 30 bps | −41.4 (t −12.88***, n 1503) | −39.5 (t −13.41***, n 1503) | −56.0 (t −14.19***, n 1503) | −54.0 (t −15.06***, n 1503) |
| spread 35 bps | −46.4 (t −14.49***, n 1503) | −44.5 (t −15.18***, n 1503) | −61.0 (t −15.48***, n 1503) | −59.0 (t −16.49***, n 1503) |
| spread 40 bps | −51.4 (t −16.10***, n 1503) | −49.5 (t −16.95***, n 1503) | −66.0 (t −16.77***, n 1503) | −64.0 (t −17.91***, n 1503) |
| EDGE | −15.7 (t −4.56***, n 1462) | −13.6 (t −4.23***, n 1462) | −30.3 (t −7.42***, n 1462) | −28.1 (t −7.57***, n 1462) |
| 35 bps @ 2,500 EUR | −56.4 (t −17.70***, n 1503) | −54.5 (t −18.72***, n 1503) | −71.0 (t −18.06***, n 1503) | −69.0 (t −19.34***, n 1503) |
| 35 bps @ 10,000 EUR | −41.4 (t −12.88***, n 1503) | −39.5 (t −13.41***, n 1503) | −56.0 (t −14.19***, n 1503) | −54.0 (t −15.06***, n 1503) |

## 6. Strategie-Sicht (informativ, kein Trial)

Tagesrendite = Mittel der Netto-Renditen der Trades des Tages (0 ohne Trade); Sharpe annualisiert (√252); DSR bei N = 6 ohne Registrierung.

| Auswahl | Variante | Kosten | Trades | Treffer | Ø brutto | Ø netto | Σ netto EUR | Sharpe | MaxDD (Σ Tagesrendite) | PSR | DSR (N=6) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | E1→A | primary | 1503 | 0.263 | −1.4 | −46.4 | −34886 | −10.21 | −174.23 % | 0.000 | 0.000 |
| all | E1→A | edge | 1462 | 0.399 | −1.4 | −15.7 | −11465 | −3.42 | −55.07 % | 0.000 | 0.000 |
| all | E2→A | primary | 1503 | 0.254 | +0.5 | −44.5 | −33426 | −10.40 | −165.55 % | 0.000 | 0.000 |
| all | E2→A | edge | 1462 | 0.416 | +0.5 | −13.6 | −9915 | −3.08 | −46.21 % | 0.000 | 0.000 |
| all | E1→B | primary | 1503 | 0.243 | −3.7 | −61.0 | −45816 | −10.18 | −231.67 % | 0.000 | 0.000 |
| all | E1→B | edge | 1462 | 0.356 | −3.7 | −30.3 | −22130 | −5.15 | −111.93 % | 0.000 | 0.000 |
| all | E2→B | primary | 1503 | 0.246 | −1.8 | −59.0 | −44351 | −10.03 | −222.94 % | 0.000 | 0.000 |
| all | E2→B | edge | 1462 | 0.365 | −1.8 | −28.1 | −20576 | −4.84 | −103.03 % | 0.000 | 0.000 |
| cap3 | E1→A | primary | 994 | 0.251 | −2.9 | −47.9 | −23830 | −10.07 | −179.81 % | 0.000 | 0.000 |
| cap3 | E1→A | edge | 970 | 0.385 | −2.9 | −17.1 | −8302 | −3.55 | −59.85 % | 0.000 | 0.000 |
| cap3 | E2→A | primary | 994 | 0.243 | −0.8 | −45.8 | −22738 | −10.24 | −170.63 % | 0.000 | 0.000 |
| cap3 | E2→A | edge | 970 | 0.410 | −0.8 | −14.8 | −7186 | −3.23 | −50.73 % | 0.000 | 0.000 |
| cap3 | E1→B | primary | 994 | 0.233 | −5.5 | −62.7 | −31179 | −9.80 | −238.25 % | 0.000 | 0.000 |
| cap3 | E1→B | edge | 970 | 0.348 | −5.5 | −31.9 | −15472 | −5.05 | −117.61 % | 0.000 | 0.000 |
| cap3 | E2→B | primary | 994 | 0.237 | −3.3 | −60.5 | −30087 | −9.68 | −229.05 % | 0.000 | 0.000 |
| cap3 | E2→B | edge | 970 | 0.357 | −3.3 | −29.6 | −14356 | −4.78 | −108.46 % | 0.000 | 0.000 |

## 7. Kontrolle: Ereignistage minus Nicht-Ereignistage (unsigniert, bps)

| Ereignis | Fenster | Rendite | Ereignis Ø | Kontrolle Ø | Differenz | t | p |
|---|---|---|---|---|---|---|---|
| spike | Placebo 09:00 → 12:00 (vor Publikation) | raw | +3.9 | +2.2 | +1.6 | 0.26 | 0.799 |
| spike | Placebo 09:00 → 12:00 (vor Publikation) | excess | −0.6 | +1.5 | −2.1 | −0.29 | 0.775 |
| spike | E1 → 17:30 (offizieller Schluss) | raw | +3.9 | +1.3 | +2.5 | 0.47 | 0.641 |
| spike | E1 → 17:30 (offizieller Schluss) | excess | +4.7 | +1.9 | +2.8 | 0.50 | 0.620 |
| spike | E1 → T+1 09:00 (offizielles Open) | raw | +5.5 | +3.8 | +1.6 | 0.23 | 0.820 |
| spike | E1 → T+1 09:00 (offizielles Open) | excess | +7.1 | +4.8 | +2.3 | 0.30 | 0.763 |
| drop | Placebo 09:00 → 12:00 (vor Publikation) | raw | +8.5 | +2.2 | +6.2 | 1.00 | 0.316 |
| drop | Placebo 09:00 → 12:00 (vor Publikation) | excess | +6.5 | +1.5 | +5.0 | 0.75 | 0.456 |
| drop | E1 → 17:30 (offizieller Schluss) | raw | −0.5 | +1.3 | −1.8 | −0.34 | 0.737 |
| drop | E1 → 17:30 (offizieller Schluss) | excess | +0.7 | +1.9 | −1.2 | −0.23 | 0.821 |
| drop | E1 → T+1 09:00 (offizielles Open) | raw | +3.6 | +3.8 | −0.2 | −0.03 | 0.974 |
| drop | E1 → T+1 09:00 (offizielles Open) | excess | +5.4 | +4.8 | +0.6 | 0.08 | 0.935 |

## 8. Je Titel (E1 → 17:30, signiert, Rohrendite)

† = hält Benjamini-Hochberg (q = 5 %) über die 16 Tests der Familie.

| Titel | Ereignis | n | E1→A Ø bps (t) | Treffer | p | p_BH | E1→B Ø bps (t) | Placebo Ø bps (t) |
|---|---|---|---|---|---|---|---|---|
| RWE.DE | spike | 91 | −0.4 (−0.04) | 0.49 | 0.966 | 0.966 | +5.1 (0.40) | +8.1 (1.05) |
| RWE.DE | drop | 68 | −12.2 (−1.19) | 0.53 | 0.235 | 0.549 | −7.4 (−0.61) | −21.5 (−1.42) |
| IBE.MC | spike | 125 | +7.1 (1.32) | 0.58 | 0.187 | 0.525 | +8.9 (1.24) | −9.2 (−1.55) |
| IBE.MC | drop | 103 | −13.9 (−2.34*) | 0.39 | 0.019 | 0.197 | −25.6 (−2.85) | −21.6 (−3.56) |
| ENGI.PA | spike | 127 | +4.7 (0.83) | 0.57 | 0.407 | 0.712 | +10.1 (1.08) | −3.0 (−0.34) |
| ENGI.PA | drop | 112 | −4.1 (−0.60) | 0.45 | 0.546 | 0.764 | −24.9 (−2.71) | −12.7 (−1.56) |
| ENEL.MI | spike | 9 | −1.1 (–) | 0.33 | – | – | +30.7 (–) | −16.5 (–) |
| ENEL.MI | drop | 5 | −21.4 (–) | 0.00 | – | – | +9.8 (–) | −2.8 (–) |
| EDP.LS | spike | 122 | +1.9 (0.22) | 0.49 | 0.823 | 0.886 | +13.6 (1.27) | −19.9 (−2.27) |
| EDP.LS | drop | 100 | −3.5 (−0.46) | 0.48 | 0.643 | 0.818 | −24.1 (−1.69) | −18.3 (−2.32) |
| FORTUM.HE | spike | 142 | +2.2 (0.23) | 0.51 | 0.818 | 0.886 | −10.1 (−0.78) | +11.6 (1.11) |
| FORTUM.HE | drop | 179 | −7.6 (−1.03) | 0.45 | 0.304 | 0.608 | +1.8 (0.20) | −14.7 (−1.97) |
| ELE.MC | spike | 125 | +7.4 (1.37) | 0.50 | 0.169 | 0.525 | +10.3 (1.42) | +3.1 (0.33) |
| ELE.MC | drop | 104 | −14.9 (−2.20*) | 0.36 | 0.028 | 0.197 | −28.8 (−2.15) | −14.5 (−1.89) |
| VER.VI | spike | 54 | +5.1 (0.64) | 0.48 | 0.520 | 0.764 | +3.7 (0.33) | −23.9 (−1.40) |
| VER.VI | drop | 37 | +20.3 (1.34) | 0.46 | 0.180 | 0.525 | +13.0 (0.79) | +10.1 (0.78) |

## 9. Teilperioden (Liefertag) und Schwellen-Sensitivität (brutto, signiert, bps)

| Periode | Variante | alle | Spikes | Drops |
|---|---|---|---|---|
| hourly MTU | E1→A | −3.3 (t −0.02, n 757) | −3.8 (t −0.17, n 395) | −2.7 (t 0.78, n 362) |
| hourly MTU | E2→A | −2.9 (t 0.03, n 757) | −3.2 (t −0.43, n 395) | −2.5 (t 0.92, n 362) |
| hourly MTU | E1→B | −7.5 (t −0.76, n 757) | −4.4 (t −0.10, n 395) | −10.9 (t 0.66, n 362) |
| hourly MTU | E2→B | −7.1 (t −0.77, n 757) | −3.8 (t −0.22, n 395) | −10.7 (t 0.74, n 362) |
| 15-min MTU | E1→A | +0.4 (t 0.00, n 746) | +11.7 (t 1.44, n 400) | −12.6 (t −0.72, n 346) |
| 15-min MTU | E2→A | +4.0 (t 0.97, n 746) | +15.7 (t 2.23*, n 400) | −9.6 (t −0.35, n 346) |
| 15-min MTU | E1→B | +0.1 (t −0.53, n 746) | +16.4 (t 1.43, n 400) | −18.8 (t −2.03*, n 346) |
| 15-min MTU | E2→B | +3.6 (t 0.30, n 746) | +20.5 (t 2.03*, n 400) | −15.9 (t −1.66, n 346) |

| Schwelle | Variante | alle brutto | alle netto (Primär) | Spikes brutto | Drops brutto |
|---|---|---|---|---|---|
| ±20% | E1→A | −1.4 (t −0.01, n 1503) | −46.4 (t −14.49***, n 1503) | +4.0 (t 0.86, n 795) | −7.5 (t 0.10, n 708) |
| ±20% | E2→A | +0.5 (t 0.77, n 1503) | −44.5 (t −15.18***, n 1503) | +6.3 (t 1.22, n 795) | −6.0 (t 0.39, n 708) |
| ±20% | E1→B | −3.7 (t −0.91, n 1503) | −61.0 (t −15.48***, n 1503) | +6.1 (t 0.80, n 795) | −14.8 (t −0.58, n 708) |
| ±20% | E2→B | −1.8 (t −0.37, n 1503) | −59.0 (t −16.49***, n 1503) | +8.4 (t 0.99, n 795) | −13.3 (t −0.39, n 708) |
| ±10% | E1→A | −1.7 (t −0.30, n 2164) | −46.7 (t −16.06***, n 2164) | +1.8 (t 0.35, n 1143) | −5.6 (t −0.43, n 1021) |
| ±10% | E2→A | −0.9 (t −0.05, n 2164) | −45.9 (t −16.89***, n 2164) | +3.0 (t 0.48, n 1143) | −5.2 (t −0.25, n 1021) |
| ±10% | E1→B | −3.3 (t −0.79, n 2164) | −59.9 (t −18.55***, n 2164) | +3.2 (t 0.87, n 1143) | −10.5 (t −1.34, n 1021) |
| ±10% | E2→B | −2.5 (t −0.60, n 2164) | −59.1 (t −19.63***, n 2164) | +4.4 (t 0.93, n 1143) | −10.1 (t −1.19, n 1021) |
| ±30% | E1→A | −1.9 (t 0.02, n 1146) | −46.9 (t −12.38***, n 1146) | +5.1 (t 1.38, n 589) | −9.3 (t −0.71, n 557) |
| ±30% | E2→A | −0.7 (t 0.54, n 1146) | −45.7 (t −13.22***, n 1146) | +6.4 (t 1.59, n 589) | −8.2 (t −0.44, n 557) |
| ±30% | E1→B | −6.3 (t −1.17, n 1146) | −63.6 (t −13.93***, n 1146) | +4.0 (t 0.98, n 589) | −17.3 (t −1.36, n 557) |
| ±30% | E2→B | −5.1 (t −0.87, n 1146) | −62.4 (t −15.10***, n 1146) | +5.3 (t 1.06, n 589) | −16.2 (t −1.18, n 557) |

## 10. Umfang der Tests und Reproduktion

300 Tests (path 48, per_ticker 84, control 12, verdict 28, costs 32, subperiods 24, sensitivity 72) - zählen als Vorab-Exploration jeder späteren Registrierung.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.analysis.intraday_auction_impulse
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_intraday_auction_impulse.py
```
