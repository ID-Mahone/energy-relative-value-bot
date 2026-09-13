import schedule
import time
import logging
import subprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def run_daily_job():
    logging.info("⏰ Starte automatischen Daily Pipeline Run...")
    try:
        subprocess.run(["python3", "main.py", "--mode", "mock"], check=True)
        logging.info("✅ Daily Job erfolgreich ausgeführt.")
    except Exception as e:
        logging.error(f"❌ Fehler beim Ausführen des Daily Jobs: {e}")

# Täglich um 18:00 Uhr nach dem Day-Ahead Clearing ausführen
schedule.every().day.at("18:00").do(run_daily_job)

if __name__ == "__main__":
    logging.info("⏳ Scheduler gestartet. Warte auf tägliches Ausführungsintervall (18:00 Uhr)...")
    logging.info("Zum Beenden STRG+C drücken.")
    while True:
        schedule.run_pending()
        time.sleep(60)
