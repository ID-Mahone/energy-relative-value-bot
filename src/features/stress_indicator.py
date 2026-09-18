import polars as pl
import numpy as np

class StressIndicatorEngine:
    def __init__(self, atr_window: int = 24, rvol_window: int = 168):
        self.atr_window = atr_window
        self.rvol_window = rvol_window

    def compute_indicators(self, df_stock: pl.DataFrame) -> pl.DataFrame:
        """
        Calculates ATR for dynamic stop-loss and Relative Volume (RVOL) for volume absorption.
        Expects columns: ['timestamp', 'high', 'low', 'close', 'volume']
        """
        return df_stock.with_columns([
            # 1. True Range (TR)
            pl.max_horizontal(
                pl.col("high") - pl.col("low"),
                (pl.col("high") - pl.col("close").shift(1)).abs(),
                (pl.col("low") - pl.col("close").shift(1)).abs()
            ).alias("tr")
        ]).with_columns([
            # 2. Average True Range (ATR)
            pl.col("tr").rolling_mean(window_size=self.atr_window).alias("atr"),
            
            # 3. Relative Volume (RVOL = Current Volume / 7-Day Moving Average Volume)
            (pl.col("volume") / pl.col("volume").rolling_mean(window_size=self.rvol_window)).alias("rvol")
        ]).with_columns([
            # 4. Dynamic Stop Loss Distance (1.5x ATR)
            (pl.col("atr") * 1.5).alias("dynamic_stop_dist"),
            
            # 5. Volume Absorption Signal (RVOL Peak > 2.0 with exhaustion)
            ((pl.col("rvol") > 2.0) & (pl.col("volume") < pl.col("volume").shift(1))).alias("volume_absorption")
        ])
