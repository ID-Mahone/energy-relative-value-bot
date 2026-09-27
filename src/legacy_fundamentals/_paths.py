"""Path shim for the restored legacy modules (replaces the deleted ``src/utils/config.py``).

The original (main@78a9030) also called ``load_dotenv()`` and created both directories at import time. The shim
keeps only the two paths - no import side effects. Both directories are tracked in git (``.gitkeep``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.config import DATA_DIR

RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
