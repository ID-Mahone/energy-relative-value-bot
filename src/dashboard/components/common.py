"""Shared helpers of the terminal components: palette, HTML escaping, file signatures, durations.

Palette: dark-surface steps of the validated reference palette (categorical slots 1-3, the blue ↔ red diverging pair
and the fixed status colours). The dashboard runs on Streamlit's dark theme (``.streamlit/config.toml``); status
colours never carry meaning alone - every badge has an icon and a text label.
"""

from __future__ import annotations

import html
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd

# categorical (dark-surface steps; slots 1-3 validate all-pairs)
SERIES_BLUE: Final[str] = "#3987e5"
SERIES_ORANGE: Final[str] = "#d95926"
SERIES_AQUA: Final[str] = "#199e70"
# diverging pair (blue ↔ red) with a neutral midpoint
DIVERGING_COOL: Final[str] = "#3987e5"
DIVERGING_WARM: Final[str] = "#e66767"
NEUTRAL_MID: Final[str] = "#383835"
# text / recessive marks on the dark surface
TEXT_SECONDARY: Final[str] = "#c3c2b7"
MUTED_GRAY: Final[str] = "#8b8a84"
# status (fixed, always paired with an icon + label)
STATUS_GOOD: Final[str] = "#0ca30c"
STATUS_WARNING: Final[str] = "#fab219"
STATUS_CRITICAL: Final[str] = "#d03b3b"

MISSING_TEXT: Final[str] = "–"


def rgba(hex_color: str, alpha: int = 255) -> list[int]:
    """``#rrggbb`` → ``[r, g, b, a]`` (deck.gl colour accessor).

    Raises:
        ValueError: not a ``#rrggbb`` string or alpha outside 0-255.
    """
    text = hex_color.lstrip("#")
    if len(text) != 6 or not 0 <= alpha <= 255:
        raise ValueError(f"Ungültige Farbe {hex_color!r} / Alpha {alpha}.")
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def is_missing(value: Any) -> bool:
    """None, NaN, NaT or an empty string."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return math.isnan(value)
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def esc(value: Any, missing: str = MISSING_TEXT) -> str:
    """HTML-escaped text of an *untrusted* value (AIS names, REMIT free text, …); ``missing`` for empty values.

    The tooltips of pydeck and the HTML ticker substitute values verbatim, and AIS 6-bit text may contain
    ``<``, ``>``, ``&``, ``"`` and ``'`` - every value shown in HTML passes through here.
    """
    if is_missing(value):
        return missing
    return html.escape(str(value), quote=True)


def file_signature(paths: Iterable[Path]) -> tuple[tuple[str, int, int], ...]:
    """(path, mtime_ns, size) of every existing file - a cache key that changes when a log is appended."""
    out: list[tuple[str, int, int]] = []
    for path in sorted({Path(p) for p in paths}):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if path.is_file():
            out.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(out)


def fmt_duration(seconds: float | None) -> str:
    """Signed compact duration: ``12.4 s``, ``3.2 min``, ``5.1 h``, ``2.3 d``."""
    if seconds is None or not math.isfinite(seconds):
        return MISSING_TEXT
    sign = "−" if seconds < 0 else ""
    s = abs(seconds)
    if s < 120:
        return f"{sign}{s:.1f} s"
    if s < 7_200:
        return f"{sign}{s / 60:.1f} min"
    if s < 172_800:
        return f"{sign}{s / 3_600:.1f} h"
    return f"{sign}{s / 86_400:.1f} d"


def fmt_utc(ts: Any, fmt: str = "%Y-%m-%d %H:%M:%S UTC") -> str:
    """Timestamp → UTC text (``–`` if missing)."""
    if is_missing(ts):
        return MISSING_TEXT
    stamp = pd.Timestamp(ts)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return str(stamp.strftime(fmt))


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """``frame.to_dict("records")`` with string keys (the frames here have string column names)."""
    return cast(list[dict[str, Any]], frame.to_dict("records"))


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")
