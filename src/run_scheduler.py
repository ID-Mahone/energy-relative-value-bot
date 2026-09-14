import schedule
import time
import subprocess
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def job():
    logging.info("⏰ Starte automatischen stündlichen Pipeline-Durchlauf...")
    try:
        subprocess.run(["python3", "main.py", "--mode", "live"], check=True)
    except Exception as e:
        logging.error(f"❌ Fehler bei der automatischen Ausführung: {e}")

# Führt die Pipeline zu jeder vollen Stunde aus
schedule.every().hour.at(":00").do(job)

logging.info("🚀 Energy Bot Scheduler gestartet! Pipeline läuft stündlich zur vollen Stunde.")

# Initialer Durchlauf beim Start
job()

while True:
    schedule.run_pending()
    time.sleep(10)
