from pathlib import Path

import joblib
import pandas as pd

from features import CATEGORICAL, FEATURE_COLUMNS

MODEL_PATH = Path("models") / "overrun_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("The overrun model is missing. Run: python train_overrun.py")
    return joblib.load(MODEL_PATH)


def forecast(record):
    """Returns the chance a project overruns its budget, using its planning inputs only."""
    bundle = load_model()
    row = pd.DataFrame([record])[FEATURE_COLUMNS]
    for column in FEATURE_COLUMNS:
        if column not in CATEGORICAL:
            row[column] = pd.to_numeric(row[column], errors="coerce")
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return {
        "probability": probability,
        "threshold_pct": bundle["threshold_pct"],
        "cv_accuracy": bundle["cv_accuracy"],
        "cv_auc": bundle["cv_auc"],
        "baseline": bundle["baseline"],
        "inputs": row.iloc[0].to_dict(),
    }