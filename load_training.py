import getpass
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parent
RESULT_COLUMNS = ["schedule_delay_days", "actual_duration_days", "budget_overrun_pct",
                  "actual_budget_uah", "deliverable_completion_pct", "quality_score_1_5"]

df = pd.read_csv(ROOT / "data" / "training.csv", sep=";", decimal=",")
df = df.drop(columns=RESULT_COLUMNS)
df = df.astype(object).where(pd.notna(df), None)
cols = list(df.columns)

password = getpass.getpass("PostgreSQL password (typing is hidden): ")
with psycopg.connect(host="localhost", port=5432, dbname="project_intel",
                     user="postgres", password=password) as con:
    with con.cursor() as cur:
        cur.execute("TRUNCATE training_projects RESTART IDENTITY")
        cur.executemany(
            f"INSERT INTO training_projects ({', '.join(cols)}) "
            f"VALUES ({', '.join(['%s'] * len(cols))})",
            df.values.tolist())
print(f"Loaded {len(df)} rows with {len(cols)} columns")