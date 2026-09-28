# Frontier 3: Renewable Imbalance & Grid Shock Engine (Wind/Solar-Prognosefehler → EUR-Versorger)

Erzeugt 2026-09-28T22:04:57+00:00 von `src/analysis/renewable_imbalance_engine.py` · Code-Commit `d43cdf3272` · Spezifikation `imbalance-v1-2026-09-28` (SHA-256 `7f7d67322393accf`) · Imbalance-Dateien, Tages-Snapshot `2026-09-27` und 1h-Store mit SHA-256 in der JSON.

**Explorative Dev-Messung, kein DSR-Trial:** 2018-2026 liegt im verbrauchten Holdout des EUR-Sleeves (§4d), das 1h-Fenster im Fenster von Frontier 1. Spezifikation vor dem ersten Lauf auf echten Renditen committet (blind); `data/dsr_trial_log.json` unverändert, DSR bei N = 30 nur informativ. Tabellen generiert (`data/fundamental/imbalance_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (28.09.2026, von Hand)

**Kurzfassung: kein handelbarer Imbalance-Impuls - 0 von 25 vorab registrierten Urteilen PASS, 0 von 136 Tests der
BH-Familie signifikant (Rohrendite wie Überrendite; kleinstes p_BH 0.372 bzw. 0.464).** Einziger Lauf auf echten
Renditen: Code-Commit `d43cdf3` (Vorab-Registrierung, Spezifikation `7f7d67322393…` unverändert); EOD-Signaltage
2018-02-10 → 2026-09-25 (Tages-Snapshot 2026-09-27), 1h 2024-09-30 → 2026-09-25; je Zone × Typ × Fenster 53-148
Schocktage. Nach dem Lauf wurde nur die Legende des Berichts korrigiert (t = SE max(Newey-West, iid)), keine Zahl.

**1. EOD T+1 / T+2 (Hauptprobe, 73-268 Trades je Hypothese): nichts, das die Kosten trägt.**
- Brutto liegen alle 20 EOD-Zellen zwischen −17 und +55 bps; netto (35 bps Spread + 10 bps Kommission + FTT) sind 19
  von 20 negativ - einzige Ausnahme A/Offshore `pre|C0→C2` +10.0 bps (t 0.35).
- **A / Solar** (PV-Unterdeckung → long RWE, VER, ENGI): −11.4 … +11.0 bps, alle |t| ≤ 0.62 - weniger als die
  unbedingte Long-Drift von RWE/VER (+8.3 / +8.7 bps je Tag, nachträglich gemessen).
- **A / Wind onshore**: +5 … +19 bps, Vorzeichen kippt zwischen den Teilperioden (2018-2021 +29 … +69, 2022-2026
  −7 … −33 bps) → kein stabiler Effekt.
- **A / Wind offshore**: +17 … +55 bps (t 0.87-2.27), in beiden Teilperioden positiv, Überrendite +5 … +35 bps
  (t ≤ 2.0) - der größte EOD-Kandidat, aber **nicht richtungsspezifisch**: dieselbe Long-Position verdient auch nach
  Offshore-*Über*deckung (Gegen-Schock `post|C0→C2` +46.7 bps, t 2.35; `post|O1→C2` +41.0, t 2.24). Das ist Drift bzw.
  ein gemeinsamer Faktor von RWE/VER (T+2-Drift +16.6 / +17.1 bps) plus Rauschen, keine Information aus dem
  Prognosefehler; getragen von VER.VI (`pre|C0→C2` +75 bps, t 2.29, p_BH 0.43).
- **B** (Überdeckung → short EDPR, SLR, ERG): EOD in 6 von 8 Zellen falsches Vorzeichen, Solar alle |t| ≤ 0.38.

**2. Intraday 13:00 → 17:30 (1h, zwei Jahre, 32-51 Trades je Hypothese): nominal die größten Schätzer, aber nicht
belastbar.**
- B / Wind onshore +55.9 bps (t 2.70, p_BH 0.372; Latenz E2 +55.6, t 2.87), netto +10.9 (t 0.53), mit EDGE-Kosten
  +31.0 (t 1.40). Nur 32 Trades (EDPR 16, ERG 16); bei ±1.5σ halbiert (+25.1, t 1.55, n 53), mit der
  Intraday-Prognose A40 +21.6 (t 0.78). Der Gegen-Schock (short nach Unterdeckung) verdient ähnlich (B/Solar +42.4,
  t 1.67): Die Renditetitel fielen 2024-2026 nachmittags systematisch (short 13:00 → Schluss über alle Sitzungen:
  EDPR +12.5, SLR +13.0, ERG +6.2 bps, nachträglich) - Sektordrift, kein Schocksignal.
- A / Wind onshore +24.3 bps (t 2.63, p_BH 0.372), netto −20.7 (t −1.97), EDGE +6.3 (t 0.85). A / Solar −4.6.

**3. Tag 0 (nicht handelbar): die Reaktion ist gleichzeitig, nicht nachlaufend.** Nach Nachmittags-Unterdeckung
schließen die A-Titel schon am selben Tag höher (Solar +31.5 bps, t 2.37; Wind onshore +27.3, t 2.01; C−1 → C0),
Offshore-Unterdeckung am Vormittag bewegt sie schon während des Fensters (+39.4 bps, t 2.50, Open → 12:00). Was der
Markt in Echtzeit sieht (Live-Einspeisung der ÜNB, Intraday-Strompreise), ist vor der ENTSO-E-Veröffentlichung
(≤ 1 h nach der MTU) eingepreist; T+1/T+2 zeigen keine Fortsetzung (`post|C0→C1` A/Solar +7.8, A/Wind +13.2 bps, n.s.).

**4. Falsifiziert oder unterpowert?** Die Teststärke reicht für einen handelbaren Edge: Power-Check vor dem Freeze
(synthetische Kurse, echte Signale) 0 / 250 PASS bei Martingalen, bei injizierten 60 bps auf T+1 PASS in 72 % aller
Urteile (EOD-Zellen 50-100 %). Bei 13 der 25 Urteile liegt die obere 95 %-Grenze (Mittel je Signaltag ± 1.96 SE)
unter der Kostenhürde (45 bps + FTT) - A/Solar und A/Wind onshore komplett, B/Wind EOD dreimal: **falsifiziert**.
Nicht ausgeschlossen (obere Grenze 48-100 bps) sind A/Offshore (alle 5), B/Solar (alle 5; 17-61 Signaltage, sehr
breite Intervalle) sowie B/Wind `pre|E1→C0` und `pre|C0→C2`: **nicht belegt** - und nach Punkt 1/2 ohne
richtungsspezifische Evidenz. Strategie-Sicht (informativ): alle 10 Körbe netto Sharpe −2.25 … −0.23, DSR (N = 30)
≤ 0.9 %; das Limit von 3 Positionen greift nie (3 Titel je Gruppe).

**5. Konsequenz.**
- Frontier 3 ist als explorative Dev-Messung verworfen: kein Signal, kein Veto, kein Trial;
  `data/dsr_trial_log.json` unverändert. Keine Nachkalibrierung von Fenstern, Schwellen, Mapping oder Kosten auf
  diesem Material; die 477 Tests zählen als Vorab-Exploration jeder künftigen Registrierung.
- Für die Veto-Ebene 2 (Wetter) heißt das: realisierte Prognosefehler von Wind und Solar sagen die Versorgerrenditen
  der Folgetage nicht voraus; ein Veto darauf würde Trades zufällig entfernen. Wenn überhaupt, liegt Information in
  Echtzeitdaten (Einspeisung, Intraday- und Ausgleichsenergiepreise) während der Sitzung - das wäre eine neue,
  vorab registrierte Hypothese mit eigener Datenquelle und Forward-Test.
- Verifikation: unabhängige Nachrechnung (eigener Code, direkt aus den Parquet-Dateien: Fenster, z, Schocktage,
  Renditen, SE) für A/Solar `pre|C0→C1`, A/Offshore `pre|C0→C2`, B/Solar `post|C0→C2` und B/Wind `pre|E1→C0`:
  Trades und Mittel identisch (4 Dezimalen), t identisch bzw. ±0.011 (Kleinstichproben-Faktor des Newey-West-Schätzers).
<!-- MANUAL-END -->

## 1. Design (vorab eingefroren)

| Baustein | Festlegung |
|---|---|
| Daten | ENTSO-E A75 (Ist, A16) vs. A69 (Day-Ahead-Prognose A01; Sensitivität Intraday A40) je Zone und Erzeugungstyp, stündlich (`imbalance_fetcher`); DE_LU = Deutschland (10Y1001A1001A83F) |
| Fenster (CET/CEST) | pre 08:00-12:00, post 12:00-16:00; Δ = Mittel(Ist − Prognose) über die Fensterstunden (MW); gültig nur mit allen Stunden, ohne 0-MW-Ist bei Prognose ≥ 100 MW, ohne konstanten Ist-Wert |
| Standardisierung | z = (Δ − Mittel)/SD über die gültigen Fenster der 60 Kalendertage vor d (≥ 40) |
| Schocks | A (Unterdeckung) z ≤ −2 → Gruppe A long; B (Überdeckung) z ≥ +2 → Gruppe B short; Sensitivität ±1.5, ±2.5 σ |
| Veröffentlichung | Ist ≤ 60 min nach MTU-Ende (VO 543/2013 Art. 16), DA-Prognose D−1 18:00 → Δ_pre bekannt 13:00, Δ_post 17:00 |
| Einstieg / Ausstieg | 1h: E1 = Open des ersten Bars ab 13:00 (VER 13:55), E2 = dessen Close → offizieller Schluss 17:30; EOD: Schluss T (C0) bzw. Open T+1 (O1) → Schluss der 1./2. Folgesitzung |
| Überrendite | 1h: Marktmodell vs. ^STOXX50E (β 60 Sitzungen); EOD: vs. EUR-Sleeve außerhalb der Preisregion (β 250 Handelstage) |
| Kosten | Spread 35 bps (Band 30-40; EDGE für 1h) + Kommission 10 bps + FTT über Nacht (Kaufbein, `cost_model`); Leihe nicht modelliert |
| Inferenz | Mittel je Signaltag; SE = max(Newey-West 5 Lags, iid), p aus Student-t; BH q = 5% über eine Familie je Renditetyp (Gruppe × Typ und Titel-Links × alle 8 Zellen; nur Tests mit ≥ 10 Trades an ≥ 10 Tagen) |
| Urteil | PASS ⇔ ≥ 10 Trades an ≥ 10 Tagen, brutto t ≥ 1.96 und p_BH < 5 %, netto > 0, Überrendite > 0, beide Teilperioden > 0, Latenzvariante > 0 |

## 2. Hypothesen-Mapping (vor Renditekontakt registriert)

| Gruppe | Titel | Imbalance-Zone | Typ | Fit | Preiszone (Registry) | Exposition | Position |
|---|---|---|---|---|---|---|---|
| A: Flex/Hydro long bei Unterdeckung | RWE.DE | DE_LU | solar | partial | DE_LU | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | RWE.DE | DE_LU | wind_onshore | partial | DE_LU | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | RWE.DE | DE_LU | wind_offshore | partial | DE_LU | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | VER.VI | DE_LU | solar | partial | AT | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | VER.VI | DE_LU | wind_onshore | partial | AT | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | VER.VI | DE_LU | wind_offshore | partial | AT | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | ENGI.PA | FR | solar | partial | FR | integrated | long |
| A: Flex/Hydro long bei Unterdeckung | ENGI.PA | FR | wind_onshore | partial | FR | integrated | long |
| B: Renewables short bei Überdeckung | EDPR.LS | ES | wind_onshore | partial | ES | renewables | short |
| B: Renewables short bei Überdeckung | EDPR.LS | ES | solar | partial | ES | renewables | short |
| B: Renewables short bei Überdeckung | SLR.MC | ES | solar | high | ES | renewables | short |
| B: Renewables short bei Überdeckung | ERG.MI | FR | wind_onshore | partial | IT_SUD | renewables | short |

## 3. Signal: Abdeckung, Verteilung, Schocktage (Signaltage 2018-01-01 → 2026-09-25, Kalendertage)

| Zone | Typ | Fenster | gültig | Glitch | eingefroren | erstes z | Δ Ø / SD (MW) | Δ % Median | z P1 / P99 | Schock A | Schock B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DE_LU | solar | pre | 3190/3190 | 0 | 0 | 2018-02-10 | 11 / 1249 | −0.0 % | −2.89 / 2.64 | 134 | 87 |
| DE_LU | solar | post | 3190/3190 | 0 | 0 | 2018-02-10 | −30 / 1634 | −0.2 % | −2.86 / 2.70 | 119 | 95 |
| DE_LU | wind_onshore | pre | 3190/3190 | 0 | 0 | 2018-02-10 | −126 / 1328 | −1.8 % | −3.13 / 2.83 | 120 | 100 |
| DE_LU | wind_onshore | post | 3190/3190 | 0 | 0 | 2018-02-10 | −109 / 1648 | 0.2 % | −3.44 / 2.60 | 135 | 78 |
| DE_LU | wind_offshore | pre | 3190/3190 | 0 | 0 | 2018-02-10 | −33 / 648 | −1.0 % | −3.43 / 2.55 | 141 | 76 |
| DE_LU | wind_offshore | post | 3190/3190 | 0 | 0 | 2018-02-10 | −51 / 691 | −1.4 % | −3.28 / 2.50 | 140 | 86 |
| ES | solar | pre | 3180/3190 | 0 | 0 | 2018-02-10 | −275 / 856 | −4.9 % | −3.05 / 2.52 | 137 | 77 |
| ES | solar | post | 3180/3190 | 0 | 0 | 2018-02-10 | −200 / 1291 | −1.2 % | −3.24 / 2.33 | 148 | 53 |
| ES | wind_onshore | pre | 3171/3190 | 0 | 0 | 2018-02-10 | −100 / 859 | −1.2 % | −3.41 / 2.57 | 116 | 82 |
| ES | wind_onshore | post | 3171/3190 | 0 | 0 | 2018-02-10 | −366 / 1218 | −4.2 % | −3.65 / 2.57 | 140 | 80 |
| FR | solar | pre | 3170/3190 | 0 | 0 | 2018-02-10 | 603 / 861 | 20.7 % | −2.68 / 2.72 | 126 | 98 |
| FR | solar | post | 3169/3190 | 0 | 0 | 2018-02-10 | −388 / 1188 | −5.1 % | −2.89 / 2.47 | 126 | 66 |
| FR | wind_onshore | pre | 3171/3190 | 0 | 0 | 2018-02-10 | −204 / 701 | −4.6 % | −3.27 / 2.89 | 110 | 86 |
| FR | wind_onshore | post | 3168/3190 | 1 | 0 | 2018-02-10 | −179 / 962 | −1.0 % | −3.45 / 2.90 | 127 | 94 |

## 4. Urteil je Gruppe × Typ × Primärzelle (vorab registriert)

Zelle: mittlere signierte Rendite je Trade in bps (t: Mittel je Signaltag, SE = max(Newey-West, iid), Student-t; * p < 0.05, ** < 0.01, *** < 0.001; † hält BH über die Familie).

| Gruppe | Typ | Zelle | brutto | p_BH | netto (Primärkosten) | Überrendite | Teilperioden brutto | Latenz brutto | Urteil | verfehlt |
|---|---|---|---|---|---|---|---|---|---|---|
| A | solar | pre|E1→C0 | −4.6 (t −0.45, n 51) | 0.992 | −49.6 (t −4.25***, n 51) | −4.1 (t −0.40, n 49) | −3.5 / −5.3 | −1.0 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive, latency_variant_positive |
| A | solar | pre|C0→C1 | +5.2 (t 0.62, n 268) | 0.992 | −49.3 (t −3.04**, n 268) | −0.9 (t 0.45, n 268) | −8.2 / +16.6 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| A | solar | pre|C0→C2 | −11.4 (t −0.04, n 268) | 0.992 | −65.9 (t −2.66**, n 268) | −1.7 (t 0.58, n 268) | −7.4 / −14.8 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| A | solar | post|C0→C1 | +7.8 (t −0.00, n 246) | 0.997 | −47.7 (t −4.40***, n 246) | +3.9 (t 0.01, n 246) | −2.5 / +16.1 | +4.1 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| A | solar | post|C0→C2 | +11.0 (t 0.14, n 246) | 0.992 | −44.6 (t −2.63**, n 246) | +6.8 (t 0.38, n 246) | −15.4 / +32.0 | +7.2 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| A | wind_onshore | pre|E1→C0 | +24.3 (t 2.63*, n 51) | 0.372 | −20.7 (t −1.97, n 51) | +24.2 (t 2.49*, n 46) | +16.5 / +30.7 | +20.7 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost |
| A | wind_onshore | pre|C0→C1 | +5.2 (t 0.47, n 244) | 0.992 | −49.2 (t −4.32***, n 244) | +7.8 (t 0.80, n 244) | +29.4 / −19.3 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| A | wind_onshore | pre|C0→C2 | +19.4 (t 1.10, n 244) | 0.984 | −35.1 (t −2.35*, n 244) | +10.4 (t 1.02, n 244) | +56.6 / −18.5 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| A | wind_onshore | post|C0→C1 | +13.2 (t 1.58, n 235) | 0.678 | −44.2 (t −4.25***, n 235) | +11.3 (t 1.81, n 235) | +41.1 / −7.1 | +2.8 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| A | wind_onshore | post|C0→C2 | +9.9 (t 1.27, n 235) | 0.846 | −47.5 (t −3.02**, n 235) | +11.4 (t 1.48, n 235) | +68.8 / −33.1 | −0.6 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive, latency_variant_positive |
| A | wind_offshore | pre|E1→C0 | +28.3 (t 1.69, n 50) | 0.671 | −16.7 (t −1.00, n 50) | +22.4 (t 1.24, n 44) | +4.5 / +41.7 | +22.8 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost |
| A | wind_offshore | pre|C0→C1 | +16.7 (t 0.87, n 214) | 0.992 | −28.3 (t −1.76, n 214) | +5.4 (t 0.26, n 214) | +23.6 / +12.0 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost |
| A | wind_offshore | pre|C0→C2 | +55.0 (t 2.27*, n 214) | 0.434 | +10.0 (t 0.35, n 214) | +27.8 (t 1.31, n 214) | +56.7 / +53.8 | – | ❌ FAIL | gross_significant_bh |
| A | wind_offshore | post|C0→C1 | +30.1 (t 1.66, n 194) | 0.671 | −14.9 (t −0.95, n 194) | +24.4 (t 1.70, n 194) | +32.3 / +29.0 | +17.5 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost |
| A | wind_offshore | post|C0→C2 | +39.2 (t 1.75, n 194) | 0.671 | −5.8 (t −0.35, n 194) | +35.3 (t 2.00*, n 194) | +31.8 / +42.7 | +26.6 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost |
| B | wind_onshore | pre|E1→C0 | +55.9 (t 2.70*, n 32) | 0.372 | +10.9 (t 0.53, n 32) | +49.0 (t 1.96, n 26) | +57.8 / +54.0 | +55.6 | ❌ FAIL | gross_significant_bh |
| B | wind_onshore | pre|C0→C1 | −14.5 (t −0.82, n 120) | 0.992 | −65.2 (t −3.73***, n 120) | −25.0 (t −1.78, n 120) | +0.8 / −26.7 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| B | wind_onshore | pre|C0→C2 | +8.0 (t 0.26, n 120) | 0.992 | −42.6 (t −1.53, n 120) | −5.8 (t −0.25, n 120) | −2.3 / +16.2 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| B | wind_onshore | post|C0→C1 | −13.8 (t −0.81, n 126) | 0.992 | −64.7 (t −3.74***, n 126) | +0.7 (t −0.01, n 126) | −35.4 / +17.0 | −5.5 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive, latency_variant_positive |
| B | wind_onshore | post|C0→C2 | −3.2 (t −0.08, n 126) | 0.992 | −54.1 (t −1.97, n 126) | +3.0 (t 0.16, n 126) | −29.5 / +34.1 | +5.1 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| B | solar | pre|E1→C0 | +9.9 (t 0.44, n 34) | 0.992 | −35.1 (t −1.54, n 34) | +15.7 (t 0.70, n 30) | +26.3 / −4.7 | +10.3 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, both_subperiods_positive |
| B | solar | pre|C0→C1 | +11.0 (t 0.27, n 122) | 0.992 | −41.3 (t −1.03, n 122) | −0.4 (t −0.01, n 122) | +2.6 / +15.7 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive |
| B | solar | pre|C0→C2 | −6.4 (t −0.14, n 122) | 0.992 | −58.6 (t −1.26, n 122) | −22.4 (t −0.59, n 122) | −46.4 / +16.2 | – | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| B | solar | post|C0→C1 | −5.5 (t −0.14, n 73) | 0.992 | −57.1 (t −1.63, n 73) | −9.4 (t −0.25, n 73) | −17.4 / +4.3 | +11.1 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive |
| B | solar | post|C0→C2 | −17.1 (t −0.38, n 73) | 0.992 | −68.7 (t −1.58, n 73) | −11.4 (t −0.19, n 73) | −24.2 / −11.3 | −1.0 | ❌ FAIL | gross_significant_bh, net_positive_primary_cost, excess_positive, both_subperiods_positive, latency_variant_positive |

**0 von 25 Urteilen PASS.**

## 5. Hypothesen-Familie Gruppe × Typ, alle Zellen (Rohrendite, signiert, bps)

| Gruppe | Typ | pre|E1→C0 | pre|E2→C0 | pre|C0→C1 | pre|C0→C2 | post|C0→C1 | post|C0→C2 | post|O1→C1 | post|O1→C2 |
|---|---|---|---|---|---|---|---|---|---|
| A | solar | −4.6 (t −0.45, n 51) | −1.0 (t −0.38, n 51) | +5.2 (t 0.62, n 268) | −11.4 (t −0.04, n 268) | +7.8 (t −0.00, n 246) | +11.0 (t 0.14, n 246) | +4.1 (t −0.42, n 246) | +7.2 (t −0.12, n 246) |
| A | wind_onshore | +24.3 (t 2.63*, n 51) | +20.7 (t 2.51*, n 51) | +5.2 (t 0.47, n 244) | +19.4 (t 1.10, n 244) | +13.2 (t 1.58, n 235) | +9.9 (t 1.27, n 235) | +2.8 (t 0.55, n 235) | −0.6 (t 0.52, n 235) |
| A | wind_offshore | +28.3 (t 1.69, n 50) | +22.8 (t 1.54, n 50) | +16.7 (t 0.87, n 214) | +55.0 (t 2.27*, n 214) | +30.1 (t 1.66, n 194) | +39.2 (t 1.75, n 194) | +17.5 (t 1.12, n 194) | +26.6 (t 1.32, n 194) |
| B | wind_onshore | +55.9 (t 2.70*, n 32) | +55.6 (t 2.87**, n 32) | −14.5 (t −0.82, n 120) | +8.0 (t 0.26, n 120) | −13.8 (t −0.81, n 126) | −3.2 (t −0.08, n 126) | −5.5 (t −0.39, n 126) | +5.1 (t 0.23, n 126) |
| B | solar | +9.9 (t 0.44, n 34) | +10.3 (t 0.51, n 34) | +11.0 (t 0.27, n 122) | −6.4 (t −0.14, n 122) | −5.5 (t −0.14, n 73) | −17.1 (t −0.38, n 73) | +11.1 (t 0.32, n 73) | −1.0 (t −0.01, n 73) |

### Einzeltitel (Links, Rohrendite)

| Titel | Zone | Typ | pre|E1→C0 | pre|E2→C0 | pre|C0→C1 | pre|C0→C2 | post|C0→C1 | post|C0→C2 | post|O1→C1 | post|O1→C2 |
|---|---|---|---|---|---|---|---|---|---|---|
| RWE.DE | DE_LU | solar | −7.5 (t −0.40, n 19) | +5.4 (t 0.30, n 19) | −2.5 (t −0.15, n 94) | −22.9 (t −0.97, n 94) | +18.6 (t 0.84, n 82) | +23.8 (t 0.81, n 82) | +21.6 (t 1.02, n 82) | +26.8 (t 0.96, n 82) |
| RWE.DE | DE_LU | wind_onshore | +36.2 (t 1.84, n 20) | +23.5 (t 1.36, n 20) | +3.8 (t 0.24, n 85) | +26.5 (t 1.07, n 85) | +5.4 (t 0.32, n 72) | +6.0 (t 0.25, n 72) | −13.1 (t −0.74, n 72) | −12.6 (t −0.55, n 72) |
| RWE.DE | DE_LU | wind_offshore | +44.5 (t 1.40, n 25) | +35.2 (t 1.53, n 25) | −2.3 (t −0.17, n 107) | +34.6 (t 1.65, n 107) | +11.8 (t 0.84, n 97) | +22.9 (t 1.17, n 97) | −0.8 (t −0.07, n 97) | +10.3 (t 0.57, n 97) |
| VER.VI | DE_LU | solar | −3.7 (t −0.15, n 19) | −1.0 (t −0.04, n 19) | −2.9 (t −0.09, n 92) | −27.3 (t −0.70, n 92) | +15.8 (t 0.61, n 80) | +18.4 (t 0.55, n 80) | +14.3 (t 0.60, n 80) | +16.7 (t 0.54, n 80) |
| VER.VI | DE_LU | wind_onshore | +6.6 (t 0.39, n 20) | +10.3 (t 0.64, n 20) | +12.3 (t 0.52, n 85) | +28.3 (t 0.91, n 85) | +3.1 (t 0.12, n 72) | −10.5 (t −0.35, n 72) | +0.2 (t 0.01, n 72) | −13.7 (t −0.48, n 72) |
| VER.VI | DE_LU | wind_offshore | +12.1 (t 0.70, n 25) | +10.3 (t 0.63, n 25) | +35.6 (t 1.49, n 107) | +75.3 (t 2.29*, n 107) | +48.4 (t 1.93, n 97) | +55.5 (t 1.86, n 97) | +35.8 (t 1.65, n 97) | +42.9 (t 1.58, n 97) |
| ENGI.PA | FR | solar | −1.6 (t −0.10, n 13) | −10.4 (t −0.55, n 13) | +23.0 (t 1.13, n 82) | +19.7 (t 0.62, n 82) | −10.3 (t −0.54, n 84) | −8.6 (t −0.29, n 84) | −22.7 (t −1.31, n 84) | −21.1 (t −0.76, n 84) |
| ENGI.PA | FR | wind_onshore | +34.6 (t 3.22**, n 11) | +34.3 (t 3.00*, n 11) | −1.3 (t −0.08, n 74) | +1.0 (t 0.05, n 74) | +27.3 (t 1.95, n 91) | +29.0 (t 1.67, n 91) | +17.5 (t 1.37, n 91) | +19.3 (t 1.10, n 91) |
| EDPR.LS | ES | wind_onshore | +52.6 (t 2.14*, n 16) | +62.1 (t 2.41*, n 16) | −8.8 (t −0.32, n 62) | +41.5 (t 0.95, n 62) | −16.2 (t −0.66, n 61) | +8.6 (t 0.27, n 61) | +1.9 (t 0.08, n 61) | +26.5 (t 0.82, n 61) |
| EDPR.LS | ES | solar | +2.6 (t 0.09, n 17) | −9.1 (t −0.39, n 17) | +17.7 (t 0.57, n 61) | +9.7 (t 0.28, n 61) | −7.5 (t −0.31, n 37) | −29.1 (t −0.69, n 37) | +10.8 (t 0.32, n 37) | −10.9 (t −0.22, n 37) |
| SLR.MC | ES | solar | +17.2 (t 0.63, n 17) | +29.6 (t 1.03, n 17) | +4.2 (t 0.08, n 61) | −22.4 (t −0.30, n 61) | −3.5 (t −0.06, n 36) | −4.9 (t −0.08, n 36) | +11.4 (t 0.19, n 36) | +9.2 (t 0.14, n 36) |
| ERG.MI | FR | wind_onshore | +59.1 (t 1.73, n 16) | +49.1 (t 1.65, n 16) | −20.7 (t −0.81, n 58) | −27.7 (t −0.62, n 58) | −11.6 (t −0.45, n 65) | −14.3 (t −0.36, n 65) | −12.5 (t −0.55, n 65) | −15.0 (t −0.41, n 65) |

BH-Familie Rohrendite: 136 Tests, davon 0 mit p_BH < 5%; kleinstes p_BH 0.372.

## 6. Hypothesen-Familie Gruppe × Typ, alle Zellen (Überrendite, signiert, bps)

| Gruppe | Typ | pre|E1→C0 | pre|E2→C0 | pre|C0→C1 | pre|C0→C2 | post|C0→C1 | post|C0→C2 | post|O1→C1 | post|O1→C2 |
|---|---|---|---|---|---|---|---|---|---|
| A | solar | −4.1 (t −0.40, n 49) | −5.3 (t −0.68, n 49) | −0.9 (t 0.45, n 268) | −1.7 (t 0.58, n 268) | +3.9 (t 0.01, n 246) | +6.8 (t 0.38, n 246) | +5.1 (t 0.07, n 244) | +7.7 (t 0.44, n 244) |
| A | wind_onshore | +24.2 (t 2.49*, n 46) | +17.7 (t 2.21*, n 46) | +7.8 (t 0.80, n 244) | +10.4 (t 1.02, n 244) | +11.3 (t 1.81, n 235) | +11.4 (t 1.48, n 235) | +7.4 (t 1.28, n 235) | +7.4 (t 1.18, n 235) |
| A | wind_offshore | +22.4 (t 1.24, n 44) | +15.4 (t 1.02, n 44) | +5.4 (t 0.26, n 214) | +27.8 (t 1.31, n 214) | +24.4 (t 1.70, n 194) | +35.3 (t 2.00*, n 194) | +16.0 (t 1.26, n 194) | +27.0 (t 1.60, n 194) |
| B | wind_onshore | +49.0 (t 1.96, n 26) | +52.6 (t 2.35*, n 26) | −25.0 (t −1.78, n 120) | −5.8 (t −0.25, n 120) | +0.7 (t −0.01, n 126) | +3.0 (t 0.16, n 126) | +4.7 (t 0.26, n 125) | +7.4 (t 0.36, n 125) |
| B | solar | +15.7 (t 0.70, n 30) | +26.1 (t 1.21, n 30) | −0.4 (t −0.01, n 122) | −22.4 (t −0.59, n 122) | −9.4 (t −0.25, n 73) | −11.4 (t −0.19, n 73) | +5.2 (t 0.18, n 73) | +2.6 (t 0.13, n 73) |

BH-Familie Überrendite: 136 Tests, davon 0 mit p_BH < 5%; kleinstes p_BH 0.464.

## 7. Tag-0-Reaktion (nicht handelbar) und Gegen-Schock-Kontrolle

Tag 0 = Rendite, bevor das Signal bekannt ist (Hypothesen-Richtung signiert).

| Gruppe | Typ | Tag 0: Open → 12:00 (während des Fensters) | Tag 0: Schluss T−1 → Schluss T (Vormittagsschock) | Tag 0: Schluss T−1 → Schluss T (Nachmittagsschock) |
|---|---|---|---|---|
| A | solar | +9.4 (t 0.56, n 51) | +9.8 (t 0.67, n 268) | +31.5 (t 2.37*, n 246) |
| A | wind_onshore | −5.4 (t −0.21, n 51) | +23.7 (t 1.67, n 244) | +27.3 (t 2.01*, n 235) |
| A | wind_offshore | +39.4 (t 2.50*, n 50) | +14.5 (t 0.70, n 214) | +23.3 (t 1.46, n 194) |
| B | wind_onshore | −24.4 (t −1.19, n 32) | +10.6 (t 0.68, n 120) | +2.4 (t 0.25, n 126) |
| B | solar | −11.9 (t −0.50, n 34) | −43.2 (t −1.67, n 122) | −39.0 (t −0.91, n 73) |

Gegen-Schock: dieselbe Position am entgegengesetzten Schock (Gruppe A long bei Überdeckung, Gruppe B short bei Unterdeckung) - bei symmetrischer Hypothese ≤ 0 erwartet.

| Gruppe | Typ | pre|E1→C0 | pre|E2→C0 | pre|C0→C1 | pre|C0→C2 | post|C0→C1 | post|C0→C2 | post|O1→C1 | post|O1→C2 |
|---|---|---|---|---|---|---|---|---|---|
| A | solar | +15.5 (t 0.24, n 36) | +17.8 (t 0.26, n 36) | −18.5 (t −0.74, n 181) | −10.3 (t 0.22, n 181) | −0.6 (t 0.28, n 175) | +8.0 (t 0.64, n 175) | −21.8 (t −0.88, n 175) | −12.4 (t −0.04, n 175) |
| A | wind_onshore | −8.2 (t −0.74, n 52) | +2.2 (t 0.03, n 52) | −6.6 (t −0.18, n 199) | −13.6 (t 0.14, n 199) | −9.3 (t −0.14, n 176) | +10.4 (t 0.86, n 176) | −14.0 (t −0.61, n 176) | +5.6 (t 0.65, n 176) |
| A | wind_offshore | −23.7 (t −1.11, n 18) | −18.9 (t −1.02, n 18) | −8.9 (t −0.31, n 91) | +2.5 (t 0.12, n 91) | +14.8 (t 0.81, n 126) | +46.7 (t 2.35*, n 126) | +8.9 (t 0.65, n 126) | +41.0 (t 2.24*, n 126) |
| B | wind_onshore | +7.1 (t 0.28, n 23) | +4.5 (t 0.17, n 23) | +5.4 (t 0.22, n 131) | −3.8 (t −0.27, n 131) | −3.7 (t −0.09, n 166) | −5.9 (t −0.21, n 166) | +0.8 (t 0.31, n 166) | −1.2 (t 0.05, n 166) |
| B | solar | +42.4 (t 1.67, n 22) | +59.9 (t 1.87, n 22) | +4.6 (t 0.21, n 178) | +42.4 (t 1.40, n 178) | −1.7 (t −0.06, n 164) | +24.0 (t 0.61, n 164) | +20.3 (t 0.82, n 164) | +45.9 (t 1.22, n 164) |

## 8. Kosten je Primärzelle (netto, bps je Trade)

| Gruppe | Typ | Zelle | Ø FTT | brutto | nur Kommission + FTT | Spread 30 bps | Spread 35 bps | Spread 40 bps | EDGE (nur 1h) | 35 bps @ 2,500 EUR | 35 bps @ 10,000 EUR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | solar | pre|E1→C0 | 0.0 | −4.6 (t −0.45, n 51) | −14.6 (t −1.30, n 51) | −44.6 (t −3.83***, n 51) | −49.6 (t −4.25***, n 51) | −54.6 (t −4.68***, n 51) | −22.4 (t −1.86, n 51) | −59.6 (t −5.10***, n 51) | −44.6 (t −3.83***, n 51) |
| A | solar | pre|C0→C1 | 9.5 | +5.2 (t 0.62, n 268) | −14.3 (t −0.88, n 268) | −44.3 (t −2.73**, n 268) | −49.3 (t −3.04**, n 268) | −54.3 (t −3.35***, n 268) | – | −59.3 (t −3.66***, n 268) | −44.3 (t −2.73**, n 268) |
| A | solar | pre|C0→C2 | 9.5 | −11.4 (t −0.04, n 268) | −30.9 (t −1.11, n 268) | −60.9 (t −2.44*, n 268) | −65.9 (t −2.66**, n 268) | −70.9 (t −2.88**, n 268) | – | −75.9 (t −3.10**, n 268) | −60.9 (t −2.44*, n 268) |
| A | solar | post|C0→C1 | 10.5 | +7.8 (t −0.00, n 246) | −12.7 (t −1.85, n 246) | −42.7 (t −4.03***, n 246) | −47.7 (t −4.40***, n 246) | −52.7 (t −4.76***, n 246) | – | −57.7 (t −5.12***, n 246) | −42.7 (t −4.03***, n 246) |
| A | solar | post|C0→C2 | 10.5 | +11.0 (t 0.14, n 246) | −9.6 (t −1.03, n 246) | −39.6 (t −2.40*, n 246) | −44.6 (t −2.63**, n 246) | −49.6 (t −2.86**, n 246) | – | −54.6 (t −3.09**, n 246) | −39.6 (t −2.40*, n 246) |
| A | wind_onshore | pre|E1→C0 | 0.0 | +24.3 (t 2.63*, n 51) | +14.3 (t 1.61, n 51) | −15.7 (t −1.46, n 51) | −20.7 (t −1.97, n 51) | −25.7 (t −2.48*, n 51) | +6.3 (t 0.85, n 51) | −30.7 (t −2.99**, n 51) | −15.7 (t −1.46, n 51) |
| A | wind_onshore | pre|C0→C1 | 9.5 | +5.2 (t 0.47, n 244) | −14.2 (t −1.49, n 244) | −44.2 (t −3.91***, n 244) | −49.2 (t −4.32***, n 244) | −54.2 (t −4.72***, n 244) | – | −59.2 (t −5.12***, n 244) | −44.2 (t −3.91***, n 244) |
| A | wind_onshore | pre|C0→C2 | 9.5 | +19.4 (t 1.10, n 244) | −0.1 (t −0.34, n 244) | −30.1 (t −2.06*, n 244) | −35.1 (t −2.35*, n 244) | −40.1 (t −2.64**, n 244) | – | −45.1 (t −2.93**, n 244) | −30.1 (t −2.06*, n 244) |
| A | wind_onshore | post|C0→C1 | 12.3 | +13.2 (t 1.58, n 235) | −9.2 (t −0.98, n 235) | −39.2 (t −3.79***, n 235) | −44.2 (t −4.25***, n 235) | −49.2 (t −4.72***, n 235) | – | −54.2 (t −5.19***, n 235) | −39.2 (t −3.79***, n 235) |
| A | wind_onshore | post|C0→C2 | 12.3 | +9.9 (t 1.27, n 235) | −12.5 (t −0.61, n 235) | −42.5 (t −2.67**, n 235) | −47.5 (t −3.02**, n 235) | −52.5 (t −3.36***, n 235) | – | −57.5 (t −3.70***, n 235) | −42.5 (t −2.67**, n 235) |
| A | wind_offshore | pre|E1→C0 | 0.0 | +28.3 (t 1.69, n 50) | +18.3 (t 1.09, n 50) | −11.7 (t −0.70, n 50) | −16.7 (t −1.00, n 50) | −21.7 (t −1.30, n 50) | +10.9 (t 0.63, n 48) | −26.7 (t −1.60, n 50) | −11.7 (t −0.70, n 50) |
| A | wind_offshore | pre|C0→C1 | 0.0 | +16.7 (t 0.87, n 214) | +6.7 (t 0.29, n 214) | −23.3 (t −1.47, n 214) | −28.3 (t −1.76, n 214) | −33.3 (t −2.05*, n 214) | – | −38.3 (t −2.35*, n 214) | −23.3 (t −1.47, n 214) |
| A | wind_offshore | pre|C0→C2 | 0.0 | +55.0 (t 2.27*, n 214) | +45.0 (t 1.84, n 214) | +15.0 (t 0.57, n 214) | +10.0 (t 0.35, n 214) | +5.0 (t 0.14, n 214) | – | −0.0 (t −0.07, n 214) | +15.0 (t 0.57, n 214) |
| A | wind_offshore | post|C0→C1 | 0.0 | +30.1 (t 1.66, n 194) | +20.1 (t 1.08, n 194) | −9.9 (t −0.66, n 194) | −14.9 (t −0.95, n 194) | −19.9 (t −1.24, n 194) | – | −24.9 (t −1.54, n 194) | −9.9 (t −0.66, n 194) |
| A | wind_offshore | post|C0→C2 | 0.0 | +39.2 (t 1.75, n 194) | +29.2 (t 1.28, n 194) | −0.8 (t −0.12, n 194) | −5.8 (t −0.35, n 194) | −10.8 (t −0.58, n 194) | – | −15.8 (t −0.82, n 194) | −0.8 (t −0.12, n 194) |
| B | wind_onshore | pre|E1→C0 | 0.0 | +55.9 (t 2.70*, n 32) | +45.9 (t 2.22*, n 32) | +15.9 (t 0.77, n 32) | +10.9 (t 0.53, n 32) | +5.9 (t 0.28, n 32) | +31.0 (t 1.40, n 29) | +0.9 (t 0.04, n 32) | +15.9 (t 0.77, n 32) |
| B | wind_onshore | pre|C0→C1 | 5.7 | −14.5 (t −0.82, n 120) | −30.2 (t −1.72, n 120) | −60.2 (t −3.44***, n 120) | −65.2 (t −3.73***, n 120) | −70.2 (t −4.02***, n 120) | – | −75.2 (t −4.31***, n 120) | −60.2 (t −3.44***, n 120) |
| B | wind_onshore | pre|C0→C2 | 5.7 | +8.0 (t 0.26, n 120) | −7.6 (t −0.29, n 120) | −37.6 (t −1.35, n 120) | −42.6 (t −1.53, n 120) | −47.6 (t −1.71, n 120) | – | −52.6 (t −1.88, n 120) | −37.6 (t −1.35, n 120) |
| B | wind_onshore | post|C0→C1 | 5.9 | −13.8 (t −0.81, n 126) | −29.7 (t −1.73, n 126) | −59.7 (t −3.45***, n 126) | −64.7 (t −3.74***, n 126) | −69.7 (t −4.03***, n 126) | – | −74.7 (t −4.32***, n 126) | −59.7 (t −3.45***, n 126) |
| B | wind_onshore | post|C0→C2 | 5.9 | −3.2 (t −0.08, n 126) | −19.1 (t −0.67, n 126) | −49.1 (t −1.78, n 126) | −54.1 (t −1.97, n 126) | −59.1 (t −2.16*, n 126) | – | −64.1 (t −2.34*, n 126) | −49.1 (t −1.78, n 126) |
| B | solar | pre|E1→C0 | 0.0 | +9.9 (t 0.44, n 34) | −0.1 (t −0.00, n 34) | −30.1 (t −1.32, n 34) | −35.1 (t −1.54, n 34) | −40.1 (t −1.76, n 34) | −5.3 (t −0.22, n 32) | −45.1 (t −1.98, n 34) | −30.1 (t −1.32, n 34) |
| B | solar | pre|C0→C1 | 7.2 | +11.0 (t 0.27, n 122) | −6.3 (t −0.16, n 122) | −36.3 (t −0.90, n 122) | −41.3 (t −1.03, n 122) | −46.3 (t −1.15, n 122) | – | −51.3 (t −1.27, n 122) | −36.3 (t −0.90, n 122) |
| B | solar | pre|C0→C2 | 7.2 | −6.4 (t −0.14, n 122) | −23.6 (t −0.51, n 122) | −53.6 (t −1.16, n 122) | −58.6 (t −1.26, n 122) | −63.6 (t −1.37, n 122) | – | −68.6 (t −1.48, n 122) | −53.6 (t −1.16, n 122) |
| B | solar | post|C0→C1 | 6.6 | −5.5 (t −0.14, n 73) | −22.1 (t −0.62, n 73) | −52.1 (t −1.48, n 73) | −57.1 (t −1.63, n 73) | −62.1 (t −1.77, n 73) | – | −67.1 (t −1.92, n 73) | −52.1 (t −1.48, n 73) |
| B | solar | post|C0→C2 | 6.6 | −17.1 (t −0.38, n 73) | −33.7 (t −0.76, n 73) | −63.7 (t −1.46, n 73) | −68.7 (t −1.58, n 73) | −73.7 (t −1.69, n 73) | – | −78.7 (t −1.81, n 73) | −63.7 (t −1.46, n 73) |

## 9. Sensitivität (brutto / netto, bps je Trade)

| Variante | Gruppe | Typ | Zelle | brutto | netto |
|---|---|---|---|---|---|
| ±1.5σ | A | solar | pre|E1→C0 | −1.5 (t −0.01, n 105) | −46.5 (t −5.70***, n 105) |
| ±1.5σ | A | solar | pre|C0→C1 | +0.6 (t 0.40, n 536) | −55.1 (t −5.69***, n 536) |
| ±1.5σ | A | solar | pre|C0→C2 | +1.2 (t 0.49, n 536) | −54.5 (t −3.68***, n 536) |
| ±1.5σ | A | solar | post|C0→C1 | +2.6 (t −0.18, n 521) | −53.2 (t −6.11***, n 521) |
| ±1.5σ | A | solar | post|C0→C2 | +8.4 (t 0.42, n 521) | −47.4 (t −3.97***, n 521) |
| ±1.5σ | A | wind_onshore | pre|E1→C0 | +16.7 (t 2.72**, n 93) | −28.3 (t −3.11**, n 93) |
| ±1.5σ | A | wind_onshore | pre|C0→C1 | +6.7 (t 0.71, n 453) | −48.9 (t −5.70***, n 453) |
| ±1.5σ | A | wind_onshore | pre|C0→C2 | +22.1 (t 1.36, n 453) | −33.5 (t −2.69**, n 453) |
| ±1.5σ | A | wind_onshore | post|C0→C1 | +14.2 (t 1.98*, n 402) | −42.2 (t −5.08***, n 402) |
| ±1.5σ | A | wind_onshore | post|C0→C2 | +17.5 (t 1.97, n 402) | −39.0 (t −2.69**, n 402) |
| ±1.5σ | A | wind_offshore | pre|E1→C0 | +17.8 (t 1.23, n 70) | −27.2 (t −1.88, n 70) |
| ±1.5σ | A | wind_offshore | pre|C0→C1 | +6.8 (t 0.48, n 341) | −38.2 (t −2.98**, n 341) |
| ±1.5σ | A | wind_offshore | pre|C0→C2 | +46.1 (t 2.12*, n 341) | +1.1 (t 0.01, n 341) |
| ±1.5σ | A | wind_offshore | post|C0→C1 | +12.7 (t 0.87, n 324) | −32.3 (t −2.41*, n 324) |
| ±1.5σ | A | wind_offshore | post|C0→C2 | +32.0 (t 1.60, n 324) | −13.0 (t −0.72, n 324) |
| ±1.5σ | B | wind_onshore | pre|E1→C0 | +25.1 (t 1.55, n 53) | −19.9 (t −1.23, n 53) |
| ±1.5σ | B | wind_onshore | pre|C0→C1 | +3.8 (t 0.25, n 268) | −46.3 (t −3.62***, n 268) |
| ±1.5σ | B | wind_onshore | pre|C0→C2 | +20.2 (t 0.98, n 268) | −29.9 (t −1.58, n 268) |
| ±1.5σ | B | wind_onshore | post|C0→C1 | −2.0 (t −0.15, n 253) | −52.7 (t −4.21***, n 253) |
| ±1.5σ | B | wind_onshore | post|C0→C2 | +9.7 (t 0.58, n 253) | −41.0 (t −1.97*, n 253) |
| ±1.5σ | B | solar | pre|E1→C0 | +5.7 (t 0.37, n 98) | −39.3 (t −2.56*, n 98) |
| ±1.5σ | B | solar | pre|C0→C1 | +2.6 (t 0.12, n 309) | −49.5 (t −2.46*, n 309) |
| ±1.5σ | B | solar | pre|C0→C2 | −8.8 (t −0.25, n 309) | −60.9 (t −1.83, n 309) |
| ±1.5σ | B | solar | post|C0→C1 | +2.6 (t 0.15, n 261) | −49.7 (t −2.75**, n 261) |
| ±1.5σ | B | solar | post|C0→C2 | −3.5 (t −0.12, n 261) | −55.9 (t −1.96, n 261) |
| ±2.5σ | A | solar | pre|E1→C0 | −21.8 (t −1.21, n 22) | −66.8 (t −4.49***, n 22) |
| ±2.5σ | A | solar | pre|C0→C1 | −42.4 (t −1.39, n 117) | −95.2 (t −3.53***, n 117) |
| ±2.5σ | A | solar | pre|C0→C2 | −59.1 (t −1.16, n 117) | −111.9 (t −2.66**, n 117) |
| ±2.5σ | A | solar | post|C0→C1 | +2.2 (t 0.07, n 118) | −53.4 (t −2.91**, n 118) |
| ±2.5σ | A | solar | post|C0→C2 | +8.4 (t 0.30, n 118) | −47.1 (t −1.77, n 118) |
| ±2.5σ | A | wind_onshore | pre|E1→C0 | +16.6 (t 1.86, n 29) | −28.4 (t −1.73, n 29) |
| ±2.5σ | A | wind_onshore | pre|C0→C1 | +12.7 (t 0.42, n 121) | −41.5 (t −2.37*, n 121) |
| ±2.5σ | A | wind_onshore | pre|C0→C2 | +17.0 (t 0.67, n 121) | −37.2 (t −1.76, n 121) |
| ±2.5σ | A | wind_onshore | post|C0→C1 | +5.0 (t 0.62, n 129) | −52.1 (t −2.94**, n 129) |
| ±2.5σ | A | wind_onshore | post|C0→C2 | −12.5 (t −0.10, n 129) | −69.6 (t −2.96**, n 129) |
| ±2.5σ | A | wind_offshore | pre|E1→C0 | +12.9 (t 0.68, n 28) | −32.1 (t −1.70, n 28) |
| ±2.5σ | A | wind_offshore | pre|C0→C1 | +32.4 (t 1.23, n 125) | −12.6 (t −0.68, n 125) |
| ±2.5σ | A | wind_offshore | pre|C0→C2 | +38.2 (t 1.25, n 125) | −6.8 (t −0.33, n 125) |
| ±2.5σ | A | wind_offshore | post|C0→C1 | +61.9 (t 2.64*, n 103) | +16.9 (t 0.75, n 103) |
| ±2.5σ | A | wind_offshore | post|C0→C2 | +90.2 (t 2.79**, n 103) | +45.2 (t 1.39, n 103) |
| ±2.5σ | B | wind_onshore | pre|E1→C0 | +61.2 (t 2.81*, n 14) | +16.2 (t 0.74, n 14) |
| ±2.5σ | B | wind_onshore | pre|C0→C1 | −6.4 (t −0.26, n 55) | −57.2 (t −2.34*, n 55) |
| ±2.5σ | B | wind_onshore | pre|C0→C2 | +11.4 (t 0.34, n 55) | −39.5 (t −1.17, n 55) |
| ±2.5σ | B | wind_onshore | post|C0→C1 | +17.9 (t 0.89, n 64) | −33.6 (t −1.66, n 64) |
| ±2.5σ | B | wind_onshore | post|C0→C2 | +50.3 (t 1.42, n 64) | −1.1 (t −0.03, n 64) |
| ±2.5σ | B | solar | pre|E1→C0 | +8.4 (t 0.34, n 18) | −36.6 (t −1.50, n 18) |
| ±2.5σ | B | solar | pre|C0→C1 | +21.4 (t 0.29, n 54) | −30.3 (t −0.40, n 54) |
| ±2.5σ | B | solar | pre|C0→C2 | −19.8 (t −0.27, n 54) | −71.5 (t −0.98, n 54) |
| ±2.5σ | B | solar | post|C0→C1 | −26.8 (t −0.40, n 26) | −76.4 (t −1.14, n 26) |
| ±2.5σ | B | solar | post|C0→C2 | +6.0 (t 0.10, n 26) | −43.6 (t −0.75, n 26) |
| Intraday-Prognose (A40) | A | solar | pre|E1→C0 | −11.1 (t −1.41, n 66) | −56.1 (t −4.68***, n 66) |
| Intraday-Prognose (A40) | A | solar | pre|C0→C1 | +1.7 (t 0.15, n 273) | −52.8 (t −3.70***, n 273) |
| Intraday-Prognose (A40) | A | solar | pre|C0→C2 | −19.8 (t −0.66, n 273) | −74.4 (t −3.31**, n 273) |
| Intraday-Prognose (A40) | A | solar | post|C0→C1 | +11.4 (t 0.46, n 264) | −45.5 (t −4.10***, n 264) |
| Intraday-Prognose (A40) | A | solar | post|C0→C2 | +0.7 (t −0.00, n 264) | −56.1 (t −3.11**, n 264) |
| Intraday-Prognose (A40) | A | wind_onshore | pre|E1→C0 | +17.6 (t 2.67*, n 43) | −27.4 (t −1.96, n 43) |
| Intraday-Prognose (A40) | A | wind_onshore | pre|C0→C1 | −0.1 (t −0.21, n 205) | −57.7 (t −5.36***, n 205) |
| Intraday-Prognose (A40) | A | wind_onshore | pre|C0→C2 | +5.4 (t −0.00, n 205) | −52.2 (t −3.92***, n 205) |
| Intraday-Prognose (A40) | A | wind_onshore | post|C0→C1 | +0.5 (t 0.11, n 235) | −56.6 (t −5.30***, n 235) |
| Intraday-Prognose (A40) | A | wind_onshore | post|C0→C2 | −3.5 (t 0.30, n 235) | −60.6 (t −3.75***, n 235) |
| Intraday-Prognose (A40) | A | wind_offshore | pre|E1→C0 | +0.7 (t 0.05, n 48) | −44.3 (t −2.99**, n 48) |
| Intraday-Prognose (A40) | A | wind_offshore | pre|C0→C1 | +16.2 (t 1.06, n 237) | −28.8 (t −2.02*, n 237) |
| Intraday-Prognose (A40) | A | wind_offshore | pre|C0→C2 | +52.5 (t 2.09*, n 237) | +7.5 (t 0.19, n 237) |
| Intraday-Prognose (A40) | A | wind_offshore | post|C0→C1 | +10.2 (t 0.69, n 217) | −34.8 (t −2.15*, n 217) |
| Intraday-Prognose (A40) | A | wind_offshore | post|C0→C2 | +26.1 (t 1.21, n 217) | −18.9 (t −0.87, n 217) |
| Intraday-Prognose (A40) | B | wind_onshore | pre|E1→C0 | +21.6 (t 0.78, n 19) | −23.4 (t −0.85, n 19) |
| Intraday-Prognose (A40) | B | wind_onshore | pre|C0→C1 | −7.3 (t −0.33, n 87) | −57.1 (t −2.90**, n 87) |
| Intraday-Prognose (A40) | B | wind_onshore | pre|C0→C2 | −10.4 (t −0.35, n 87) | −60.3 (t −1.90, n 87) |
| Intraday-Prognose (A40) | B | wind_onshore | post|C0→C1 | −4.5 (t −0.45, n 102) | −55.7 (t −3.71***, n 102) |
| Intraday-Prognose (A40) | B | wind_onshore | post|C0→C2 | +13.1 (t 0.40, n 102) | −38.1 (t −1.55, n 102) |
| Intraday-Prognose (A40) | B | solar | pre|E1→C0 | +19.1 (t 0.91, n 38) | −25.9 (t −1.23, n 38) |
| Intraday-Prognose (A40) | B | solar | pre|C0→C1 | +33.2 (t 0.78, n 102) | −20.4 (t −0.48, n 102) |
| Intraday-Prognose (A40) | B | solar | pre|C0→C2 | −7.6 (t −0.16, n 102) | −61.3 (t −1.31, n 102) |
| Intraday-Prognose (A40) | B | solar | post|C0→C1 | +11.0 (t 0.19, n 54) | −41.4 (t −0.72, n 54) |
| Intraday-Prognose (A40) | B | solar | post|C0→C2 | −39.1 (t −0.68, n 54) | −91.5 (t −1.59, n 54) |

## 10. Strategie-Sicht (informativ, kein Trial)

Je Gruppe und Zelle ein Trade je Titel und Tag (größtes |z| über die Typen), Tagesrendite = Mittel der Netto-Renditen (0 ohne Trade) auf dem Handelskalender; Sharpe √252; DSR bei N = 30 ohne Registrierung. Mehrtägige Trades werden am Signaltag gebucht.

| Gruppe | Zelle | Auswahl | Trades | Treffer | Ø brutto | Ø netto | Σ netto EUR | Sharpe | MaxDD (Σ Tagesrendite) | PSR | DSR (N=30) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | pre|E1→C0 | all | 132 | 0.356 | +18.9 | −26.1 | −1722 | −2.25 | −19.34 % | 0.001 | 0.000 |
| A | pre|E1→C0 | cap3 | 132 | 0.356 | +18.9 | −26.1 | −1722 | −2.25 | −19.34 % | 0.001 | 0.000 |
| A | pre|C0→C1 | all | 667 | 0.363 | +2.2 | −49.8 | −16608 | −1.92 | −209.87 % | 0.000 | 0.000 |
| A | pre|C0→C1 | cap3 | 667 | 0.363 | +2.2 | −49.8 | −16608 | −1.92 | −209.87 % | 0.000 | 0.000 |
| A | pre|C0→C2 | all | 667 | 0.412 | +10.9 | −41.2 | −13724 | −1.25 | −193.55 % | 0.000 | 0.000 |
| A | pre|C0→C2 | cap3 | 667 | 0.412 | +10.9 | −41.2 | −13724 | −1.25 | −193.55 % | 0.000 | 0.000 |
| A | post|C0→C1 | all | 619 | 0.352 | +13.6 | −39.8 | −12330 | −1.80 | −173.00 % | 0.000 | 0.000 |
| A | post|C0→C1 | cap3 | 619 | 0.352 | +13.6 | −39.8 | −12330 | −1.80 | −173.00 % | 0.000 | 0.000 |
| A | post|C0→C2 | all | 619 | 0.422 | +15.2 | −38.3 | −11840 | −1.29 | −164.96 % | 0.000 | 0.000 |
| A | post|C0→C2 | cap3 | 619 | 0.422 | +15.2 | −38.3 | −11840 | −1.29 | −164.96 % | 0.000 | 0.000 |
| B | pre|E1→C0 | all | 66 | 0.409 | +32.2 | −12.8 | −423 | −0.23 | −8.56 % | 0.375 | 0.009 |
| B | pre|E1→C0 | cap3 | 66 | 0.409 | +32.2 | −12.8 | −423 | −0.23 | −8.56 % | 0.375 | 0.009 |
| B | pre|C0→C1 | all | 239 | 0.368 | −3.0 | −54.5 | −6515 | −1.04 | −99.93 % | 0.005 | 0.000 |
| B | pre|C0→C1 | cap3 | 239 | 0.368 | −3.0 | −54.5 | −6515 | −1.04 | −99.93 % | 0.005 | 0.000 |
| B | pre|C0→C2 | all | 239 | 0.414 | −0.4 | −51.9 | −6201 | −0.65 | −84.42 % | 0.025 | 0.000 |
| B | pre|C0→C2 | cap3 | 239 | 0.414 | −0.4 | −51.9 | −6201 | −0.65 | −84.42 % | 0.025 | 0.000 |
| B | post|C0→C1 | all | 196 | 0.378 | −10.7 | −61.9 | −6064 | −1.29 | −101.50 % | 0.000 | 0.000 |
| B | post|C0→C1 | cap3 | 196 | 0.378 | −10.7 | −61.9 | −6064 | −1.29 | −101.50 % | 0.000 | 0.000 |
| B | post|C0→C2 | all | 196 | 0.362 | −4.7 | −55.9 | −5482 | −0.77 | −87.11 % | 0.010 | 0.000 |
| B | post|C0→C2 | cap3 | 196 | 0.362 | −4.7 | −55.9 | −5482 | −0.77 | −87.11 % | 0.010 | 0.000 |

## 11. Umfang der Tests und Reproduktion

477 Tests (family_raw 136, family_excess 136, day0 15, control 40, sensitivity 150) - zählen als Vorab-Exploration jeder späteren Registrierung.

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_imbalance_fetcher.py tests/test_renewable_imbalance.py
```
