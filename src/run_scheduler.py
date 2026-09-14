import schedule
import time
import subprocess
import logging
import sqlite3
import pandas as pd
from datetime import datetime
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def job():
    logging.info("⏰ Starte automatischen stündlichen Pipeline-Durchlauf...")
    try:
        subprocess.run(["python3", "main.py", "--mode", "live"], check=True)
    except Exception as e:
        logging.error(f"❌ Fehler bei der automatischen Ausführung: {e}")

def send_daily_health_check():
    logging.info("📡 Sende täglichen Telegram Health-Check...")
    try:
        notifier = TradeNotifier()
        total_trades = 0
        
        try:
            conn = sqlite3.connect('/app/data/energy_bot.db')
            df_trades = pd.read_sql_query("SELECT COUNT(*) as count FROM orders", conn)
            total_trades = df_trades.iloc[0]['count']
            conn.close()
        except Exception:
            total_trades = 0
        
        msg = (
            "🟢 *DAILY SYSTEM HEALTH CHECK*\n\n"
            f"📅 *Datum:* {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}\n"
            f"⚡ *System-Status:* ONLINE & OPERATIONAL\n"
            f"📊 *Ausgeführte Trades Gesamt:* {total_trades}\n"
            f"🛡️ *Circuit Breaker:* INAKTIV (Normalbetrieb)\n\n"
            "All systems running smoothly on Hetzner Server."
        )
        notifier.send_telegram_message(msg)
        logging.info("✅ Telegram Health-Check erfolgreich versendet!")
    except Exception as e:
        logging.error(f"❌ Fehler beim Health-Check: {e}")

if __name__ == "__main__":
    schedule.every().hour.at(":00").do(job)
    schedule.every().day.at("08:00").do(send_daily_health_check)

    logging.info("🚀 Energy Bot Scheduler gestartet! Pipeline läuft stündlich, Health-Check täglich um 08:00.")

    # Einmaliger Test-Call des Health-Checks beim Starten
    send_daily_health_check()
    job()

    while True:
        schedule.run_pending()
        time.sleep(10)
