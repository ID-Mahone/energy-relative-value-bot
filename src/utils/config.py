import os
from pathlib import Path
from dotenv import load_dotenv

# Lade .env Datei aus dem Root-Verzeichnis
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY")
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Stellen sicher, dass die Datenverzeichnisse existieren
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

