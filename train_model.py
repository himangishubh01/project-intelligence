import getpass
from pathlib import Path

import joblib
import pandas as pd
import psycopg
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import ADDED, CATEGORICAL, FEATURE_COLUMNS, NUMERIC, add_features

TARGET = "target_project_risk_class"
MODEL_PATH = Path("models") / "model.joblib"


def load_training(password):
    columns = FEATURE_COLUMNS + [TARGET]
    with psycopg.connect(host="localhost", port=5432, dbname="project_intel",
                         user="postgres", password=password) as con:
        cur = con.execute(f"SELECT {', '.join(columns)} FROM training_projects")
        return pd.DataFrame(cur.fetchall(), columns=columns)


def build(estimator):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC + ADDED),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", prep),
        ("model", estimator),
    ])


CANDIDATES = {
    "Logistic regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
    "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
    "Extra trees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3,
                                        class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                        l2_regularization=1.0,
                                                        class_weight="balanced", random_state=42),
}


def main():
    password = getpass.getpass("PostgreSQL password: ")
    df = load_training(password)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    print(f"Rows: {len(df)}")
    print(f"Accuracy of always guessing 'low' (the baseline to beat): {(y == 'low').mean():.3f}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, estimator in CANDIDATES.items():
        pred = cross_val_predict(build(clone(estimator)), X, y, cv=cv)
        acc = accuracy_score(y, pred)
        macro = f1_score(y, pred, average="macro")
        results[name] = (acc, macro)
        print(f"{name:20s} CV accuracy {acc:.3f}   CV macro F1 {macro:.3f}")

    best_name = max(results, key=lambda n: results[n][1])
    best_acc, best_f1 = results[best_name]
    print(f"\nBest by macro F1 (fairest to the high-risk class): {best_name}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    check = build(clone(CANDIDATES[best_name])).fit(X_tr, y_tr)
    test_pred = check.predict(X_te)
    print(f"Hold-out test accuracy: {accuracy_score(y_te, test_pred):.3f}")
    print(classification_report(y_te, test_pred, zero_division=0))

    final = build(clone(CANDIDATES[best_name])).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "model_name": best_name, "threshold": 0.5,
                 "features": FEATURE_COLUMNS, "classes": list(final.classes_)}, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")

    if best_acc < 0.85:
        print(f"\nCross-validated accuracy is {best_acc:.1%}, below the 85% target. "
              "If no model passes 85%, the inputs do not contain enough information to predict "
              "the label that accurately. Say so in the report and do not tune the numbers to hit it.")


if __name__ == "__main__":
    main()