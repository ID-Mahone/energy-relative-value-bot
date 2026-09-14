IyA8IGVuZXJneS1yZWxhdGl2ZS12YWx1ZS1ib3Q+CgojI ⚡ Energy Relative-Value Trading Bot (Python 3.12 Engine)

Ein autonomer, containerisierter Trading-Bot für europäische Energieversorger (Fokus `RWE.DE`), der Preisungleichgewichte auf Basis von **ENTSO-E Day-Ahead Strompreisen** und dem **Clean Spark Spread (CSS)** unter TTF-Gas-Einbindung ausnutzt.

---

## 🏗️ System-Architektur

- **Runtime Environment:** Dockerized `python:3.12-slim` auf Hetzner VPS.
- **Data Pipeline:** Live-Ingestion von ENTSO-E (Power Day-Ahead DE-LU) und Yahoo Finance (`TTF=F` Gas Spot).
- **Feature Engineering:** Stündlicher Clean Spark Spread (CSS) mit 55% CCGT-Wirkungsgrad & rollierenden 30-Tage Z-Scores.
- **Execution Engine:** Dynamisches Fractional Kelly Sizing mit adaptiver Leverage-Skalierung (1.0x - 2.0x).
- **Monitoring & Alerting:** Streamlit Dashboard (Port 8501) inkl. CSS-Analytics Tab + Telegram Notification Engine.

---

## 📊 Clean Spark Spread (CSS) Formel

17108\text{CSS}_t = P_{\text{Power, } t} - \left( \frac{P_{\text{Gas, } t}}{0.55} \right)17108

Ein **BUY**-Signal für `RWE.DE` erfordert eine doppelte Bestätigung:
1. {\text{Power}} > +1.5\sigma$ (Spike im Strom-Spotmarkt)
2. {\text{CSS}} > +0.5\sigma$ (Expansion der Kraftwerks-Bruttomarge)

---

## 🚀 Quickstart & Operations

### 1. Docker Services starten
```bash
docker compose up -d --build
```

### 2. Live-Pipeline manuell testen
```bash
docker compose exec bot-scheduler python3 /app/main.py --mode live
```

### 3. Dashboard aufrufen
Öffne `http://<SERVER_IP>:8501` im Browser für das Live-Dashboard.
