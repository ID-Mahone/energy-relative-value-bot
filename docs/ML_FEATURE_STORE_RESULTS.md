# Modul A: Multi-Factor Feature Store & LightGBM Regime Engine (T+1 Überrendite EUR-Versorger)

Erzeugt 2026-09-29T09:35:21+00:00 von `src/analysis/ml_alpha_engine.py` · Code-Commit `f9b6fcef25` · Spezifikation `ml-v1-2026-09-29` (SHA-256 `709d70e146318279`) · Feature-Store `features-v1-2026-09-29` (SHA-256 `2c9c4f9685a22d12`).

**Explorative Dev-Messung, kein DSR-Trial:** 2018-2026 liegt im verbrauchten Holdout des EUR-Sleeves (§4d). Spezifikation, Hyperparameter (kein Tuning), CV-Design, Regime und Urteilsregel vor dem ersten Fit auf der echten Zielgröße committet; `data/dsr_trial_log.json` unverändert. Tabellen generiert (`data/fundamental/ml_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.

<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->
## 0. Befund (29.09.2026, von Hand)

**Kurzfassung: Die Fundamentaldaten tragen keinen (nicht-linearen) Informationsgehalt für die T+1-Überrendite -
0 von 6 vorab registrierten Urteilen PASS, Modul A FAIL; 0 von 37 Features und 0 von 666 Interaktionen über ihrer
Null-Importance (FWER), 0 von 27 Regime-Zellen.** Einziger realer Lauf: Code-Commit `f9b6fce` (Vorab-Registrierung,
Spezifikation `709d70e14631…`, Feature-Store `2c9c4f9685a2…` unverändert); HOLD 2023-04-27 → 2026-09-24 (862 Tage,
21 470 Titel-Tage), DEV 2018-01-02 → 2023-03-27 (1 323 Tage).

**1. Fundamentaldaten allein (V1, V5): nichts.** FUND-Regressor HOLD-IC +0.0022 (t 0.24, p_perm 0.22; Hälften
−0.015 / +0.019), 95 %-KI ≈ [−0.016, +0.020]. FUND-Classifier AUC 0.5054 (p_perm 0.095) mit **negativer**
Log-Loss-Skill (−0.19 %): die Wahrscheinlichkeiten sind schlechter als die Basisrate. Ridge FUND −0.0066. In DEV
(Purged K-Fold wie Purged Group TS Split) alle 18 Zellen |t| ≤ 1.25.

**2. Was an Struktur da ist, stammt aus den Aktien-Kontrollen, nicht aus den Fundamentaldaten (V2).** ALL +0.0137
(t 1.63), CTRL +0.0105 (t 1.31), **ALL − CTRL +0.0031 (t 0.31)**, FUND − CTRL −0.0084. Die Rotations-Null gibt
ALL-Regressor p 0.025 und ALL-Classifier AUC p 0.040 - diese Null ist aber bei −0.0035 zentriert (gegen 0: t 1.63),
beides ist kein registriertes Urteil, und der Zuwachs über die Kontrollen ist null. SHAP bestätigt es: die vier
größten Beiträge sind Sektor-/Markttrend (`sec_ret5`, `mkt_ret5`), eigene GK-Volatilität und `eua_ret20`; das stärkste
Paar ist Kontrolle × Kontrolle (`eq_gk_vol20` × `sec_ret5`).

**3. Nicht-Linearität (V3): nicht belegt.** LightGBM − Ridge (ALL) +0.0127 (t 1.24), FUND +0.0088 (t 0.77).

**4. SHAP gegen 50 Null-Importances (DEV): kein Feature, keine Interaktion informativ.** Kleinste FWER-p 0.216
(`sec_ret5`); fundamental nur marginal: `eua_ret20` (p 0.020, FWER 0.49), `pw_zdow` (0.039, FWER 0.65) - 3 marginale
Treffer bei 37 Features, unter der Null ≈ 1.9 erwartet. Interaktionen: 0/666 (FWER ≥ 0.353). Das auf DEV entdeckte
Regime R9 (`temp_anom_5d` hoch × `eua_ret20` niedrig) zeigt auf HOLD nichts (|t| ≤ 1.25). Rangstabilität über die
Folds 0.48.

**5. Regime-Subsets (V6): 0/27, kleinstes p_BH 0.804.** Das Beispiel der Aufgabe, R1 (hohe Spread-Vola + negative
Temperatur-Anomalie): integrierte +2.2 bps (t 1.35), Erneuerbare −1.7, Netze +4.6 - gegen ≈ 60 bps + FTT je
abgesichertem Trade. Die größten Punktschätzer (R4 Grid-Stress Erneuerbare short +41.9 bps, R7 Erneuerbare +38.9 bps)
beruhen auf je 74 HOLD-Zeilen, t ≤ 1.61, inkonsistenten Hälften und sind netto negativ.

**6. Ökonomie (V4): strukturell unerreichbar bei T+1.** ALL-Regressor long Top-3 / short Bottom-3: brutto +1.56 bps
je Tag, Umschlag 2.64, netto −69.9 bps je Tag (Sharpe −9.3, DSR 0), Break-even-Rundreise −8 bps. Lineare
Hochrechnung (grob): ≈ 71 bps Kosten je Tag verlangen einen IC ≈ 0.6 - das 45-fache des gemessenen ALL-IC. Eine
tägliche Neuordnung bei 45 bps Rundreise ist unabhängig vom Modell unwirtschaftlich.

**7. Falsifiziert oder unterpowert?** Power-Check vor dem Freeze (synthetische Zielgrößen, echte Features): ein
nicht-linearer Effekt mit IC ≈ 0.05 wird in 5/5 Seeds erkannt, IC ≈ 0.012 nur in 2/5, Rauschen in 0/5. Das KI des
FUND-IC schließt Werte > 0.020 aus: ein fundamentaler Tages-Edge relevanter Größe ist **falsifiziert**; ICs < 0.02 sind
nicht ausgeschlossen, aber nach Punkt 6 wirtschaftlich bedeutungslos.

**8. Konsequenz.**
- Modul A ist als explorative Dev-Messung verworfen: kein Signal, kein Veto (auch nicht Veto-Ebene 1/2), kein Trial;
  `data/dsr_trial_log.json` unverändert. Keine Nachkalibrierung von Hyperparametern, Feature-Sets, Horizont, Regimen
  oder Kosten auf diesem Material; 9 HOLD-Zellen, 4 Paarvergleiche, 18 DEV-Zellen, 200 + 50 Null-Refits, 37 + 666
  SHAP-Tests und 27 Regime-Zellen zählen als Vorab-Exploration jeder künftigen Registrierung.
- Der Feature Store bleibt als geprüfte Infrastruktur (Point-in-Time, Perturbations-Check, 37 Features, stündliche
  Zonen-Tabelle) für künftige, vorab registrierte Hypothesen - dann mit längerem Horizont (Umschlag) und Forward-Test.
  Die schwache Kontroll-Struktur (Sektor-/Markttrend) wäre eine eigene Hypothese, keine fundamentale.

**9. Verifikation und Laufprotokoll.** Unabhängige Nachrechnung (eigener Split-, IC- und Regime-Code, dieselbe
LightGBM): HOLD-IC FUND / ALL 0.00216169 / 0.01367046 (identisch auf 8 Stellen), Strategie brutto 1.5643 bps je Tag,
R1 integrierte +2.23 bps auf 2 579 Zeilen - identisch; sechs Feature-Werte direkt aus den Parquets identisch
(≤ 4e-15). Der erste Start des realen Laufs wurde nach den DEV/HOLD-Fits und 10/200 Rotationen durch einen
Container-Neustart abgebrochen, **bevor ein Ergebnis ausgegeben war**; danach Neustart desselben Commits `f9b6fce`
(feste Seeds, deterministisch). Nach dem Lauf änderte sich nur der Renderer (Beschriftung der Zeile MODUL_A,
Reproduktionsbefehl) - keine Zahl.
<!-- MANUAL-END -->

## 1. Stichprobe und Protokoll

| Baustein | Festlegung |
|---|---|
| Panel | 54867 Zeilen (Titel × Signaltag), 25 Titel, 2205 Tage |
| Ziel | `y_sector` = Rendite Schluss T → Schluss T+1 minus EXH9.DE (Ø 0.86 bps, SD 132.4 bps); Label = 1{y > 0} |
| DEV | 2018-01-02 → 2023-03-27 (1323 Tage): Purged K-Fold (k = 5, Embargo 20) und Purged Group TS Split |
| HOLD | 2023-04-27 → 2026-09-24 (862 Tage): Walk-Forward in 4 Blöcken, Lücke 21 Handelstage - **Urteil nur hier** |
| Modelle | LightGBM Regressor/Classifier (feste Parameter, kein Early Stopping), Ridge-Baseline |
| Feature-Sets | FUND (Fundamentaldaten), CTRL (Aktien-Kontrollen), ALL |
| Null | Rotation der Zielmatrix, 200 Neuschätzungen (HOLD), 50 für SHAP (DEV) |
| Kosten | Spread 35 bps + Kommission 10 bps je Rundreise + FTT auf Käufe; Regime-Trades zusätzlich ETF-Bein 15 bps |

## 2. HOLD Walk-Forward (Out-of-Sample, bindend)

| Modell · Set | Ø IC | t | p_perm | IC 1. Hälfte | IC 2. Hälfte | AUC | p_perm AUC | LogLoss-Skill | Tage |
|---|---|---|---|---|---|---|---|---|---|
| lgbm_reg · FUND | +0.0022 | +0.24 | +0.219 | −0.0149 | +0.0192 | – | – | – | 862 |
| lgbm_reg · CTRL | +0.0105 | +1.31 | – | −0.0023 | +0.0234 | – | – | – | 862 |
| lgbm_reg · ALL | +0.0137 | +1.63 | +0.025 | −0.0000 | +0.0273 | – | – | – | 862 |
| lgbm_clf · FUND | +0.0117 | +1.37 | +0.075 | +0.0098 | +0.0135 | +0.5054 | +0.095 | −0.0019 | 862 |
| lgbm_clf · CTRL | +0.0013 | +0.16 | – | −0.0014 | +0.0040 | +0.4995 | – | −0.0022 | 862 |
| lgbm_clf · ALL | +0.0151 | +1.83 | +0.030 | +0.0032 | +0.0271 | +0.5077 | +0.040 | −0.0014 | 862 |
| ridge · FUND | −0.0066 | −0.76 | – | −0.0131 | −0.0001 | – | – | – | 862 |
| ridge · CTRL | +0.0041 | +0.44 | – | −0.0195 | +0.0278 | – | – | – | 862 |
| ridge · ALL | +0.0010 | +0.11 | – | −0.0031 | +0.0051 | – | – | – | 862 |

Gepaarte Tagesdifferenzen der IC:

| Vergleich | Ø Differenz | t | p | Tage |
|---|---|---|---|---|
| ALL_minus_CTRL | +0.0031 | +0.31 | +0.758 | 862 |
| FUND_minus_CTRL | −0.0084 | −0.68 | +0.498 | 862 |
| LGBM_minus_RIDGE | +0.0127 | +1.24 | +0.216 | 862 |
| LGBM_minus_RIDGE_FUND | +0.0088 | +0.77 | +0.440 | 862 |

## 3. DEV-Diagnostik (beide CV-Schemata)

| Schema | Modell · Set | Ø IC | t | AUC |
|---|---|---|---|---|
| pkf | lgbm_reg · FUND | +0.0071 | +0.95 | – |
| pkf | lgbm_reg · CTRL | −0.0069 | −1.04 | – |
| pkf | lgbm_reg · ALL | −0.0004 | −0.06 | – |
| pkf | lgbm_clf · FUND | −0.0007 | −0.09 | +0.4921 |
| pkf | lgbm_clf · CTRL | −0.0009 | −0.15 | +0.4996 |
| pkf | lgbm_clf · ALL | +0.0014 | +0.19 | +0.4969 |
| pkf | ridge · FUND | −0.0043 | −0.58 | – |
| pkf | ridge · CTRL | −0.0039 | −0.53 | – |
| pkf | ridge · ALL | −0.0018 | −0.24 | – |
| pgts | lgbm_reg · FUND | −0.0003 | −0.04 | – |
| pgts | lgbm_reg · CTRL | −0.0070 | −0.94 | – |
| pgts | lgbm_reg · ALL | +0.0036 | +0.46 | – |
| pgts | lgbm_clf · FUND | +0.0099 | +1.25 | +0.5041 |
| pgts | lgbm_clf · CTRL | +0.0029 | +0.41 | +0.5039 |
| pgts | lgbm_clf · ALL | −0.0047 | −0.61 | +0.5016 |
| pgts | ridge · FUND | −0.0011 | −0.13 | – |
| pgts | ridge · CTRL | −0.0038 | −0.46 | – |
| pgts | ridge · ALL | −0.0032 | −0.38 | – |

## 4. SHAP (DEV, Purged K-Fold, ALL-Regressor) gegen 50 Null-Importances

Rangstabilität über die Folds (mittlere paarweise Spearman-Korrelation): +0.481 (Classifier +0.476).

| Feature | Familie | Ø |SHAP| (bps) | Null-Ø (bps) | Verhältnis | p marginal | p FWER (max-stat) | informativ |
|---|---|---|---|---|---|---|---|
| sec_ret5 | equity | 2.969 | 1.316 | +2.26 | +0.020 | +0.216 | ❌ |
| mkt_ret5 | equity | 2.278 | 1.292 | +1.76 | +0.059 | +0.627 | ❌ |
| eua_ret20 | commodity | 2.136 | 1.091 | +1.96 | +0.020 | +0.490 | ❌ |
| eq_gk_vol20 | equity | 1.666 | 1.059 | +1.57 | +0.059 | +0.922 | ❌ |
| pw_zdow | power | 1.288 | 0.740 | +1.74 | +0.039 | +0.647 | ❌ |
| g_de_fr_z60 | power | 1.241 | 1.350 | +0.92 | +0.608 | +1.000 | ❌ |
| eq_ret5_x | equity | 1.202 | 0.880 | +1.37 | +0.157 | +1.000 | ❌ |
| temp_anom_5d | weather | 1.163 | 0.669 | +1.74 | +0.078 | +0.647 | ❌ |
| ttf_ret5 | commodity | 1.148 | 1.235 | +0.93 | +0.569 | +1.000 | ❌ |
| eua_ret5 | commodity | 1.032 | 1.180 | +0.87 | +0.627 | +1.000 | ❌ |
| css_rv_rel20 | power | 1.020 | 0.750 | +1.36 | +0.157 | +1.000 | ❌ |
| cds_margin_share | power | 0.908 | 0.829 | +1.09 | +0.314 | +1.000 | ❌ |
| ttf_z250 | commodity | 0.851 | 0.954 | +0.89 | +0.549 | +1.000 | ❌ |
| ttf_ret20 | commodity | 0.835 | 0.995 | +0.84 | +0.627 | +1.000 | ❌ |
| eq_ret1_x | equity | 0.829 | 0.830 | +1.00 | +0.471 | +1.000 | ❌ |
| css_cds_ratio | power | 0.823 | 1.032 | +0.80 | +0.686 | +1.000 | ❌ |
| temp_anom_1d | weather | 0.800 | 0.827 | +0.97 | +0.549 | +1.000 | ❌ |
| hdd_anom_5d | weather | 0.783 | 0.687 | +1.14 | +0.314 | +1.000 | ❌ |
| eq_gap_x | equity | 0.777 | 0.730 | +1.06 | +0.373 | +1.000 | ❌ |
| xz_diff_z60 | power | 0.750 | 0.819 | +0.92 | +0.549 | +1.000 | ❌ |
| sec_gk_vol20 | equity | 0.743 | 1.026 | +0.72 | +0.745 | +1.000 | ❌ |
| coal_ret20 | commodity | 0.742 | 1.078 | +0.69 | +0.882 | +1.000 | ❌ |
| sec_ret20 | equity | 0.731 | 1.329 | +0.55 | +0.961 | +1.000 | ❌ |
| grid_stress_keur_h | imbalance | 0.706 | 0.661 | +1.07 | +0.392 | +1.000 | ❌ |
| imb_z_post | imbalance | 0.696 | 0.583 | +1.19 | +0.196 | +1.000 | ❌ |
| eq_ret20_x | equity | 0.691 | 0.862 | +0.80 | +0.686 | +1.000 | ❌ |
| eq_vol_ratio | equity | 0.651 | 0.674 | +0.97 | +0.471 | +1.000 | ❌ |
| imb_z_pre | imbalance | 0.637 | 0.815 | +0.78 | +0.765 | +1.000 | ❌ |
| ttf_rv20 | commodity | 0.621 | 1.055 | +0.59 | +0.922 | +1.000 | ❌ |
| css_gk_rel20 | power | 0.542 | 0.833 | +0.65 | +0.784 | +1.000 | ❌ |
| cds_zdow | power | 0.542 | 0.733 | +0.74 | +0.725 | +1.000 | ❌ |
| css_margin_share | power | 0.505 | 0.900 | +0.56 | +0.922 | +1.000 | ❌ |
| css_zdow | power | 0.496 | 0.858 | +0.58 | +0.961 | +1.000 | ❌ |
| grid_stress_x | imbalance | 0.451 | 0.665 | +0.68 | +0.784 | +1.000 | ❌ |
| exposure | static | 0.447 | 0.651 | +0.69 | +0.863 | +1.000 | ❌ |
| xz_diff_rel | power | 0.434 | 0.790 | +0.55 | +0.882 | +1.000 | ❌ |
| g_es_pt_rel | power | 0.139 | 0.683 | +0.20 | +1.000 | +1.000 | ❌ |

Stärkste SHAP-Interaktionen (Ø |φ_ij| × 2, FWER über alle 666 Paare):

| Feature 1 | Feature 2 | Ø |Interaktion| (bps) | Verhältnis zu Null-Ø | p marginal | p FWER | informativ |
|---|---|---|---|---|---|---|
| eq_gk_vol20 | sec_ret5 | 0.4972 | +4.54 | +0.020 | +0.373 | ❌ |
| sec_ret5 | mkt_ret5 | 0.4115 | +2.03 | +0.078 | +1.000 | ❌ |
| eua_ret20 | sec_ret5 | 0.3270 | +2.43 | +0.039 | +1.000 | ❌ |
| eua_ret5 | mkt_ret5 | 0.3121 | +2.24 | +0.059 | +1.000 | ❌ |
| temp_anom_5d | eq_gk_vol20 | 0.2897 | +4.63 | +0.020 | +0.353 | ❌ |
| g_de_fr_z60 | sec_ret5 | 0.2792 | +1.74 | +0.078 | +1.000 | ❌ |
| temp_anom_5d | eua_ret20 | 0.2734 | +4.27 | +0.020 | +0.569 | ❌ |
| g_de_fr_z60 | eq_gk_vol20 | 0.2733 | +2.67 | +0.039 | +0.980 | ❌ |
| css_zdow | eua_ret20 | 0.2731 | +3.18 | +0.020 | +0.941 | ❌ |
| g_de_fr_z60 | mkt_ret5 | 0.2644 | +1.57 | +0.078 | +1.000 | ❌ |
| pw_zdow | sec_ret5 | 0.2436 | +3.21 | +0.020 | +0.941 | ❌ |
| eua_ret20 | eq_ret20_x | 0.2371 | +2.97 | +0.020 | +0.941 | ❌ |
| cds_margin_share | sec_ret5 | 0.2325 | +2.48 | +0.020 | +1.000 | ❌ |
| cds_margin_share | eq_gk_vol20 | 0.2297 | +2.72 | +0.039 | +0.980 | ❌ |
| eq_gap_x | eq_gk_vol20 | 0.2241 | +3.28 | +0.020 | +0.941 | ❌ |
| ttf_ret5 | mkt_ret5 | 0.2080 | +1.56 | +0.098 | +1.000 | ❌ |
| eq_ret20_x | sec_ret5 | 0.2072 | +2.29 | +0.020 | +1.000 | ❌ |
| hdd_anom_5d | eua_ret20 | 0.2053 | +3.13 | +0.020 | +0.941 | ❌ |
| eq_ret5_x | sec_ret5 | 0.1994 | +2.23 | +0.039 | +1.000 | ❌ |
| sec_ret5 | sec_ret20 | 0.1980 | +1.01 | +0.392 | +1.000 | ❌ |

SHAP-Abhängigkeit der Top-Features (Ø SHAP je Dezil, bps):

- `sec_ret5`: -0.05: -4.96 · -0.02: -5.34 · -0.01: -1.04 · -0.00: +2.40 · -0.00: +1.90 · 0.00: +1.81 · 0.01: +2.02 · 0.02: +2.05 · 0.02: +1.78 · 0.04: +2.91
- `mkt_ret5`: -0.05: +3.06 · -0.02: +3.50 · -0.01: +2.99 · -0.00: +1.80 · 0.00: -1.89 · 0.01: -2.09 · 0.01: -1.22 · 0.01: -1.00 · 0.02: -1.05 · 0.04: -1.14
- `eua_ret20`: -0.20: +0.80 · -0.08: -2.31 · -0.03: -1.86 · -0.00: -1.92 · 0.03: -1.85 · 0.06: -1.34 · 0.09: +0.31 · 0.12: +2.54 · 0.15: +2.06 · 0.22: +1.97
- `eq_gk_vol20`: 0.12: -1.06 · 0.15: -1.09 · 0.17: -0.98 · 0.18: -0.94 · 0.20: -0.87 · 0.22: -0.84 · 0.24: -0.84 · 0.27: -0.95 · 0.32: -0.99 · 0.52: +6.56
- `pw_zdow`: -2.57: -1.18 · -1.21: -1.13 · -0.71: -1.10 · -0.38: -1.74 · -0.06: -1.36 · 0.27: +0.42 · 0.68: +0.60 · 1.11: +1.72 · 1.69: +1.84 · 3.40: +0.79
- `g_de_fr_z60`: -2.57: -2.23 · -0.94: -0.24 · -0.46: +0.61 · -0.14: +1.07 · 0.11: +1.19 · 0.32: +0.69 · 0.50: +0.42 · 0.65: -0.74 · 0.81: -2.14 · 1.39: +1.40

## 5. Regime-Subsets (Schwellen aus DEV, Test auf HOLD)

| Regime | Definition | DEV-Zeilen | HOLD-Zeilen | Modell-IC im Regime | t |
|---|---|---|---|---|---|
| R1_high_vol_cold | `css_gk_rel20 >= q0.67 & temp_anom_5d <= q0.33` | 3580 | 4500 | +0.0226 | +1.04 |
| R2_high_vol_warm | `css_gk_rel20 >= q0.67 & temp_anom_5d >= q0.67` | 4300 | 6021 | +0.0054 | +0.31 |
| R3_spark_compression | `css_zdow <= abs-1.5` | 3966 | 2502 | +0.0447 | +1.63 |
| R4_grid_stress | `grid_stress_x >= q0.90` | 1854 | 643 | +0.0258 | +0.38 |
| R5_gas_rally | `ttf_ret5 >= q0.90` | 3295 | 1732 | +0.0328 | +1.04 |
| R6_gas_crash | `ttf_ret5 <= q0.10` | 3291 | 1896 | +0.0015 | +0.05 |
| R7_zone_dislocation_up | `xz_diff_z60 >= abs2.0` | 1100 | 937 | −0.0839 | −1.39 |
| R8_zone_dislocation_down | `xz_diff_z60 <= abs-2.0` | 1079 | 628 | +0.0421 | +0.47 |
| R9_shap_top_pair | `temp_anom_5d >= q0.67 & eua_ret20 <= q0.33` | 3994 | 2872 | −0.0043 | −0.18 |

| Regime | Gruppe | DEV | HOLD | Richtung (DEV) | HOLD signiert (bps) | t | p_BH | netto (bps) | Hälften | PASS |
|---|---|---|---|---|---|---|---|---|---|---|
| R1_high_vol_cold | integrated | 2172 | 2579 | long | +2.2 | +1.35 | +0.804 | −68.2 | +5.1 / +7.2 | ❌ |
| R1_high_vol_cold | renewables | 262 | 582 | short | −1.7 | −0.39 | +0.862 | −72.1 | +2.3 / −8.9 | ❌ |
| R1_high_vol_cold | networks | 1146 | 1339 | short | +4.6 | +0.51 | +0.862 | −64.0 | +10.1 / −4.8 | ❌ |
| R2_high_vol_warm | integrated | 2557 | 3428 | short | −2.3 | −0.87 | +0.804 | −73.5 | +3.7 / −9.4 | ❌ |
| R2_high_vol_warm | renewables | 346 | 790 | short | +1.4 | +0.29 | +0.862 | −68.8 | +12.7 / −12.1 | ❌ |
| R2_high_vol_warm | networks | 1397 | 1803 | long | +0.1 | +0.18 | +0.887 | −68.9 | −2.0 / +3.3 | ❌ |
| R3_spark_compression | integrated | 2163 | 1355 | short | −3.0 | −1.23 | +0.804 | −75.0 | −8.6 / −1.8 | ❌ |
| R3_spark_compression | renewables | 545 | 327 | long | −6.1 | −0.93 | +0.804 | −76.8 | −12.7 / −8.8 | ❌ |
| R3_spark_compression | networks | 1258 | 820 | long | −3.8 | −1.29 | +0.804 | −73.5 | −12.7 / +0.1 | ❌ |
| R4_grid_stress | integrated | 969 | 358 | long | −0.7 | +0.64 | +0.862 | −71.2 | −8.4 / +14.6 | ❌ |
| R4_grid_stress | renewables | 252 | 74 | short | +41.9 | +1.61 | +0.804 | −28.1 | +6.6 / +68.8 | ❌ |
| R4_grid_stress | networks | 633 | 211 | long | +2.4 | −0.13 | +0.894 | −64.6 | −21.7 / +14.0 | ❌ |
| R5_gas_rally | integrated | 1843 | 970 | short | −1.9 | −0.48 | +0.862 | −73.7 | −6.6 / +3.3 | ❌ |
| R5_gas_rally | renewables | 396 | 208 | long | −4.2 | −0.32 | +0.862 | −75.6 | −5.2 / −3.7 | ❌ |
| R5_gas_rally | networks | 1056 | 554 | short | +1.2 | +0.26 | +0.862 | −69.1 | −1.8 / +5.3 | ❌ |
| R6_gas_crash | integrated | 1839 | 1060 | long | −1.6 | −0.43 | +0.862 | −72.6 | −2.7 / −0.4 | ❌ |
| R6_gas_crash | renewables | 396 | 228 | long | −5.6 | −0.37 | +0.862 | −76.2 | −6.3 / −4.8 | ❌ |
| R6_gas_crash | networks | 1056 | 608 | short | −6.8 | −1.12 | +0.804 | −76.3 | −8.4 / −5.0 | ❌ |
| R7_zone_dislocation_up | integrated | 694 | 530 | long | −5.4 | −1.44 | +0.804 | −74.5 | −7.2 / −13.1 | ❌ |
| R7_zone_dislocation_up | renewables | 68 | 74 | long | +38.9 | +1.09 | +0.804 | −31.1 | −8.5 / +108.5 | ❌ |
| R7_zone_dislocation_up | networks | 338 | 333 | short | −9.4 | −0.74 | +0.862 | −78.0 | +2.4 / −19.5 | ❌ |
| R8_zone_dislocation_down | integrated | 497 | 339 | long | −14.3 | −1.68 | +0.804 | −90.1 | −24.4 / +2.0 | ❌ |
| R8_zone_dislocation_down | renewables | 244 | 135 | long | −20.0 | −0.92 | +0.804 | −90.9 | −4.9 / −20.3 | ❌ |
| R8_zone_dislocation_down | networks | 338 | 154 | short | +0.4 | +0.37 | +0.862 | −73.5 | +9.2 / +1.8 | ❌ |
| R9_shap_top_pair | integrated | 2293 | 1674 | short | −2.1 | −1.04 | +0.804 | −72.5 | +1.4 / −16.7 | ❌ |
| R9_shap_top_pair | renewables | 422 | 313 | short | +6.9 | +1.25 | +0.804 | −63.3 | +12.2 / +21.2 | ❌ |
| R9_shap_top_pair | networks | 1279 | 885 | long | +4.8 | +0.64 | +0.862 | −63.7 | −1.6 / +10.4 | ❌ |

## 6. Strategie-Sicht (informativ; V4 auf ALL-Regressor)

| Modell · Set | brutto Ø (bps/Tag) | brutto Sharpe | netto Ø (bps/Tag) | netto Sharpe | DSR (N = 11) | Ø Umschlag | Break-even Rundreise (bps) |
|---|---|---|---|---|---|---|---|
| lgbm_reg · ALL | +1.56 | +0.21 | −69.87 | −9.26 | +0.000 | +2.64 | −8.0 |
| lgbm_reg · FUND | −1.77 | −0.25 | −70.42 | −9.82 | +0.000 | +2.56 | −10.0 |
| lgbm_reg · CTRL | +1.77 | +0.23 | −70.06 | −9.05 | +0.000 | +2.64 | −8.1 |
| lgbm_clf · ALL | +5.23 | +0.81 | −67.14 | −10.18 | +0.000 | +2.66 | −5.5 |
| lgbm_clf · FUND | +1.42 | +0.23 | −70.01 | −11.00 | +0.000 | +2.64 | −8.0 |
| ridge · ALL | −3.48 | −0.46 | −57.68 | −7.37 | +0.000 | +1.96 | −13.8 |

## 7. Urteile (vorab registriert)

| Urteil | Ergebnis | Kriterien |
|---|---|---|
| V1_fundamental_information | ❌ FAIL | mean_ic_positive ✅, t_ge_crit ❌, perm_p_lt_alpha ❌, both_halves_positive ❌ |
| V2_incremental_over_controls | ❌ FAIL | diff_positive ✅, t_ge_crit ❌ |
| V3_nonlinearity_over_ridge | ❌ FAIL | diff_positive ✅, t_ge_crit ❌ |
| V4_tradeable_after_costs | ❌ FAIL | net_mean_positive ❌, dsr_ge_threshold ❌ |
| V5_classifier | ❌ FAIL | auc_gt_half ✅, perm_p_lt_alpha ❌ |
| V6_regime_alpha | ❌ FAIL | n_pass 0 |
| MODUL_A | ❌ FAIL | V1 ∧ V2 ∧ V4 |

## 8. Reproduktion

```bash
docker compose --profile research run --rm bot-research python3 -m src.data.weather_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.data.benchmark_fetcher --verify
docker compose --profile research run --rm bot-research python3 -m src.features.feature_store --leak-check
docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine
docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_weather_benchmark_fetchers.py tests/test_feature_store.py tests/test_ml_alpha_engine.py
```
