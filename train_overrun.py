from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from features import FEATURE_COLUMNS
from train_model import CANDIDATES, build

DATA = Path("data") / "training.csv"
MODEL_PATH = Path("models") / "overrun_model.joblib"
THRESHOLD_PCT = 30


def main():
    df = pd.read_csv(DATA, sep=";", decimal=",")
    X = df[FEATURE_COLUMNS]
    y = (pd.to_numeric(df["budget_overrun_pct"]) > THRESHOLD_PCT).astype(int)
    estimator = CANDIDATES["Logistic regression"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(build(clone(estimator)), X, y, cv=cv, method="predict_proba")[:, 1]
    cv_accuracy = accuracy_score(y, proba >= 0.5)
    cv_auc = roc_auc_score(y, proba)
    rate = y.mean()
    baseline = max(rate, 1 - rate)

    final = build(clone(estimator)).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "threshold_pct": THRESHOLD_PCT, "features": FEATURE_COLUMNS,
                 "cv_accuracy": cv_accuracy, "cv_auc": cv_auc, "baseline": baseline,
                 "overrun_rate": rate}, MODEL_PATH)

    print(f"Overrun model saved to {MODEL_PATH}")
    print(f"Projects over {THRESHOLD_PCT}%: {rate:.1%}")
    print(f"CV accuracy {cv_accuracy:.3f} (baseline {baseline:.3f}), CV AUC {cv_auc:.3f}")


if __name__ == "__main__":
    main()