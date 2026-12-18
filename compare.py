import argparse
import getpass
from pathlib import Path

import joblib
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(ROOT / "models" / "model.joblib")
pipeline, features, classes = bundle["pipeline"], bundle["features"], bundle["classes"]
CATEGORICAL = ["project_type", "industry", "methodology", "complexity", "priority"]


def connect(password):
    return psycopg.connect(host="localhost", port=5432, dbname="project_intel",
                           user="postgres", password=password)


def project_record(con, name):
    row = con.execute("SELECT id FROM projects WHERE name = %s", (name,)).fetchone()
    if row is None:
        raise SystemExit(f"No project named '{name}'. Ingest it first.")
    values = dict(con.execute("SELECT metric, value FROM project_metrics WHERE project_id = %s",
                              (row[0],)).fetchall())
    missing = [f for f in features if f not in values]
    if missing:
        raise SystemExit(f"{name} is missing these measurements: {', '.join(missing)}")
    return {f: values[f] if f in CATEGORICAL else float(values[f]) for f in features}


def low_chance(record):
    """Returns the chance of low risk, and the full set of chances."""
    proba = pipeline.predict_proba(pd.DataFrame([record], columns=features))[0]
    return float(proba[classes.index("low")]), dict(zip(classes, proba))


def explain(winner, loser):
    """For each measurement that differs, how much switching the loser's value to the winner's
    changes the winner's advantage in low-risk chance, one measurement at a time."""
    base = low_chance(loser)[0]
    effects = []
    for f in features:
        if winner[f] == loser[f]:
            continue
        changed = dict(loser)
        changed[f] = winner[f]
        effects.append((f, loser[f], winner[f], low_chance(changed)[0] - base))
    return sorted(effects, key=lambda e: -abs(e[3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two stored projects.")
    parser.add_argument("project_a")
    parser.add_argument("project_b")
    args = parser.parse_args()

    with connect(getpass.getpass("PostgreSQL password (typing is hidden): ")) as con:
        a = project_record(con, args.project_a)
        b = project_record(con, args.project_b)

    chance_a, all_a = low_chance(a)
    chance_b, all_b = low_chance(b)
    print(f"\n{args.project_a}: chance of low risk {chance_a:.0%} "
          f"(medium {all_a['medium']:.0%}, high {all_a['high']:.0%})")
    print(f"{args.project_b}: chance of low risk {chance_b:.0%} "
          f"(medium {all_b['medium']:.0%}, high {all_b['high']:.0%})")

    gap = chance_a - chance_b
    if abs(gap) < 0.02:
        print("\nResult: too close to call (the difference is under 2 points).")
        raise SystemExit

    if gap > 0:
        winner_name, loser_name, winner, loser = args.project_a, args.project_b, a, b
    else:
        winner_name, loser_name, winner, loser = args.project_b, args.project_a, b, a

    print(f"\nResult: {winner_name} is predicted to be better than {loser_name}, "
          f"by {abs(gap) * 100:.1f} points of low-risk chance.")
    print("\nWhy:")
    for f, loser_value, winner_value, effect in [e for e in explain(winner, loser) if e[3] > 0][:5]:
        print(f"- {f.replace('_', ' ')}: {winner_value} against {loser_value} "
              f"({effect * 100:+.1f} points)")
    print("\nNote: the model cannot yet reliably flag high-risk projects, "
          "so this result uses the chance of low risk.")