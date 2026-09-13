import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score
from src.models.ml_classifier import MLSignalEngine

class WalkForwardEvaluator:
    """Führt eine zeitbasierte Walk-Forward Cross-Validation ohne Lookahead Bias durch."""

    def __init__(self, target_stock: str = 'RWE', n_splits: int = 4):
        self.target = target_stock
        self.n_splits = n_splits
        self.engine = MLSignalEngine(target_stock=target_stock)

    def run_walk_forward_test(self):
        X, y = self.engine.prepare_features()
        if len(X) < 30:
            print("Zu wenig Datenpunkte für Walk-Forward Validation.")
            return

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        fold = 1
        results = []

        print(f"\n=== WALK-FORWARD CROSS-VALIDATION [{self.target}] ===")

        for train_index, test_index in tscv.split(X):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)

            results.append({
                'Fold': fold,
                'Train_Size': len(X_train),
                'Test_Size': len(X_test),
                'Accuracy': round(acc, 2),
                'Precision': round(prec, 2),
                'Recall': round(rec, 2)
            })
            fold += 1

        df_res = pd.DataFrame(results)
        print(df_res.to_string(index=False))
        print(f"\nDurchschnittliche Accuracy: {df_res['Accuracy'].mean():.2f}")
        return df_res

if __name__ == "__main__":
    evaluator = WalkForwardEvaluator(target_stock='RWE', n_splits=4)
    evaluator.run_walk_forward_test()
