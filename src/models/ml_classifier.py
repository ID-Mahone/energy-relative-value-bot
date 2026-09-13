import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class MLSignalEngine:
    """Machine Learning Signal Generator basierend auf Random Forest Classification."""

    def __init__(self, target_stock: str = 'RWE'):
        self.target = target_stock
        self.model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

    def prepare_features(self) -> tuple[pd.DataFrame, pd.Series]:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        # Feature-Aggregation auf Tagesebene
        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        daily_features = df_sig.groupby('date').agg({
            'clean_spark_spread': 'mean',
            'css_zscore': 'mean',
            'res_load_zscore': 'mean',
            'residual_load_mw': 'mean',
            'power_price_eur_mwh': 'mean'
        }).reset_index()

        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_features, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)

        # Zielvariable: Ist die Intraday-Rendite an Tag D positiv?
        open_col = f"{self.target}_Open"
        close_col = f"{self.target}_Close"
        
        if open_col not in df.columns or close_col not in df.columns:
            raise KeyError(f"Spalten für {self.target} fehlen in den Aktiendaten.")

        df['target_return'] = (df[close_col] - df[open_col]) / df[open_col]
        df['target'] = (df['target_return'].shift(-1) > 0).astype(int)

        feature_cols = ['clean_spark_spread', 'css_zscore', 'res_load_zscore', 'residual_load_mw', 'power_price_eur_mwh']
        df_clean = df.dropna(subset=feature_cols + ['target'])

        X = df_clean[feature_cols]
        y = df_clean['target']
        return X, y

    def train_and_evaluate(self):
        X, y = self.prepare_features()
        if len(X) < 20:
            print("Zu wenig Datenpunkte zum Trainieren des ML-Modells.")
            return

        # Zeitreihen-Train/Test-Split ohne Data Leakage
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        print(f"\n=== ML RANDOM FOREST EVALUATION [{self.target}] ===")
        print(classification_report(y_test, y_pred, zero_division=0))

        importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("=== FEATURE IMPORTANCE ===")
        print(importance.to_string(index=False))

if __name__ == "__main__":
    engine = MLSignalEngine(target_stock='RWE')
    engine.train_and_evaluate()
