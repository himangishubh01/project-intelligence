from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from features import FEATURE_COLUMNS
from train_model import CANDIDATES, build

DATA = Path("data") / "training.csv"
THRESHOLD_PCT = 30  # "overrun" means the budget went over plan by more than this percentage

df = pd.read_csv(DATA, sep=";", decimal=",")
X = df[FEATURE_COLUMNS]
y = (pd.to_numeric(df["budget_overrun_pct"]) > THRESHOLD_PCT).astype(int)

rate = y.mean()
baseline = max(rate, 1 - rate)
print(f"Projects that overran by more than {THRESHOLD_PCT}%: {rate:.1%}")
print(f"Accuracy of always guessing the common answer (the baseline to beat): {baseline:.3f}\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best = None
for name, estimator in CANDIDATES.items():
    proba = cross_val_predict(build(estimator), X, y, cv=cv, method="predict_proba")[:, 1]
    acc = accuracy_score(y, proba >= 0.5)
    auc = roc_auc_score(y, proba)
    print(f"{name:20s} CV accuracy {acc:.3f}   AUC {auc:.3f}")
    if best is None or auc > best[2]:
        best = (name, acc, auc)

name, acc, auc = best
print(f"\nBest by AUC: {name} (accuracy {acc:.3f}, AUC {auc:.3f})")
if auc >= 0.70:
    print("Verdict: useful signal. Planning data predicts overruns well enough to build on.")
elif auc >= 0.60:
    print("Verdict: weak signal. Planning data helps a little, not enough for a reliable tool.")
else:
    print("Verdict: no real signal. Planning data does not predict overruns.")