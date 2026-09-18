from datetime import datetime, timezone

class ExecutionTimingGuard:
    @staticmethod
    def is_closing_bell_window(dt: datetime) -> bool:
        """
        4.1 Closing Bell Rule: Restrict new entries to 17:15 - 17:25 CET (XETRA Closing Auction).
        """
        # Convert to local German time (CET/CEST) if tz-aware
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
            
        # Target window: 15:15 - 15:25 UTC (equivalent to 17:15 - 17:25 CEST)
        is_target_hour = (dt.hour == 15 or dt.hour == 17)
        is_target_minute = (15 <= dt.minute <= 25)
        return is_target_hour and is_target_minute

    @staticmethod
    def is_earnings_blackout(dt: datetime, blackout_dates: list) -> bool:
        """
        4.2 Hard Filter: Exclude signals within 48h of Earnings / Dividends.
        """
        for blackout_dt in blackout_dates:
            diff_hours = abs((dt - blackout_dt).total_seconds()) / 3600.0
            if diff_hours <= 48.0:
                return True
        return False
