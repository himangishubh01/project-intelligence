from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

DATA = Path("data") / "training.csv"
TARGET = "target_project_risk_class"
OUTCOMES = ["schedule_delay_days", "actual_duration_days", "budget_overrun_pct",
            "actual_budget_uah", "deliverable_completion_pct", "quality_score_1_5"]

df = pd.read_csv(DATA, sep=";", decimal=",")
y = df[TARGET]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Projects per risk class:")
print(y.value_counts(), "\n")

print("Average of each outcome column, by risk class:")
print(df.groupby(TARGET)[OUTCOMES].mean().round(2).T, "\n")

print("Accuracy using ONE outcome column at a time (diagnosis only):")
for col in OUTCOMES:
    x = df[[col]].fillna(df[col].median())
    score = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=42), x, y, cv=cv).mean()
    print(f"  {col:28s} {score:.3f}")

x_all = df[OUTCOMES].fillna(df[OUTCOMES].median())
score_all = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                            x_all, y, cv=cv).mean()
print(f"\nAll six outcome columns together: {score_all:.3f}")
print(f"Baseline (always 'low'): {(y == 'low').mean():.3f}")