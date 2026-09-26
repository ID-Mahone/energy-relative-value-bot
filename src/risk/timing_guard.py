"""XETRA trading-hours guard (Europe/Berlin, DST-aware, computed holidays)."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


class TimingGuard:
    """Controls execution timing based on official Frankfurt local time (Europe/Berlin).

    Dynamically accounts for Daylight Saving Time (CET/CEST) shifts and calculates
    XETRA market holidays programmatically for any given year.
    """

    @staticmethod
    def _calculate_easter(year: int) -> date:
        """Calculates Easter Sunday date for a given year using standard Meeus/Jones/Butcher algorithm."""
        a = year % 19
        b = year // 100
        c = year % 100
        d = b // 4
        e = b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i = c // 4
        k = c % 4
        l = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * l) // 451
        month = (h + l - 7 * m + 114) // 31
        day = ((h + l - 7 * m + 114) % 31) + 1
        return date(year, month, day)

    @classmethod
    def get_xetra_holidays(cls, year: int) -> set[date]:
        """Dynamically generates official XETRA trading holidays for any target year."""
        easter = cls._calculate_easter(year)

        return {
            date(year, 1, 1),              # New Year's Day
            easter - timedelta(days=2),    # Good Friday (Karfreitag)
            easter + timedelta(days=1),    # Easter Monday (Ostermontag)
            date(year, 5, 1),              # Labour Day (Tag der Arbeit)
            date(year, 12, 24),            # Christmas Eve (Heiligabend)
            date(year, 12, 25),            # Christmas Day (1. Weihnachtstag)
            date(year, 12, 26),            # Boxing Day (2. Weihnachtstag)
            date(year, 12, 31),            # New Year's Eve (Silvester)
        }

    @classmethod
    def is_market_open(cls, now: datetime | None = None) -> bool:
        """Checks if ``now`` (default: current time) is within XETRA hours (09:00-17:30 Europe/Berlin)."""
        frankfurt_tz = ZoneInfo("Europe/Berlin")
        now_local = now.astimezone(frankfurt_tz) if now is not None else datetime.now(frankfurt_tz)
        current_date = now_local.date()

        # 1. Dynamic Holiday Check for current year
        holidays_this_year = cls.get_xetra_holidays(now_local.year)
        if current_date in holidays_this_year:
            logger.info(f"⏸️ XETRA Market Holiday ({current_date}). Skipping execution cycle.")
            return False

        # 2. Weekend Filter (Saturday = 5, Sunday = 6)
        if now_local.weekday() in (5, 6):
            logger.info("⏸️ Weekend active (Market Closed). Skipping execution cycle.")
            return False

        # 3. Local Frankfurt Trading Hours Filter (09:00 to 17:30)
        market_start = now_local.replace(hour=9, minute=0, second=0, microsecond=0)
        market_end = now_local.replace(hour=17, minute=30, second=0, microsecond=0)

        if market_start <= now_local < market_end:
            return True

        logger.info(f"⏸️ Outside XETRA trading hours ({now_local.strftime('%H:%M %Z')}). Skipping execution cycle.")
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Market Open Status:", TimingGuard.is_market_open())
