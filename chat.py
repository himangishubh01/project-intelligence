import argparse
import csv
import getpass
import io
import re

import psycopg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Questions like "what is the team size?" are answered from the measurements
METRIC_WORDS = {
    "team size": "team_size",
    "team experience": "team_avg_experience_years",
    "budget": "planned_budget_uah",
    "duration": "planned_duration_months",
    "effort": "planned_effort_hours",
    "change request": "expected_change_requests",
    "turnover": "expected_team_turnover_pct",
    "data quality": "data_quality_maturity_1_5",
    "governance": "governance_maturity_1_5",
    "security": "security_requirements_level_1_5",
}
# Questions like "how many open tasks?" are counted from these CSV files
COUNT_FILES = {"task": "tasks.csv", "risk": "risks.csv", "bug": "bugs.csv",
               "team": "team.csv", "member": "team.csv"}
DONE_STATUSES = {"done", "closed", "mitigated", "resolved"}
MIN_SCORE = 0.08  # below this, we say the answer was not found


def connect(password):
    return psycopg.connect(host="localhost", port=5432, dbname="project_intel",
                           user="postgres", password=password)


def count_answer(q, documents):
    match = re.search(r"how many (?:open |closed )?(\w+)", q)
    if not match:
        return None
    noun = match.group(1)
    file_name = next((f for key, f in COUNT_FILES.items() if noun.startswith(key)), None)
    if file_name is None:
        return None
    content = next((text for name, text in documents if name.endswith(file_name)), None)
    if content is None:
        return f"This project has no {file_name} file."
    rows = [r for r in csv.DictReader(io.StringIO(content)) if any(r.values())]
    if "open" in q and rows and "status" in rows[0]:
        rows = [r for r in rows if r["status"].strip().lower() not in DONE_STATUSES]
    label = "open " if "open" in q and file_name in ("tasks.csv", "risks.csv", "bugs.csv") else ""
    return f"{len(rows)} {label}{noun} (counted from {file_name})."


def metric_answer(con, project_id, q):
    for phrase, metric in METRIC_WORDS.items():
        if phrase in q:
            row = con.execute("SELECT value FROM project_metrics WHERE project_id = %s AND metric = %s",
                              (project_id, metric)).fetchone()
            if row:
                return f"{phrase.capitalize()}: {row[0]} (from metrics.csv)."
    return None


def text_answer(chunks, q):
    if not chunks:
        return "Not found in the project files."
    texts = [text for _, text in chunks] + [q]
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                             sublinear_tf=True).fit_transform(texts)
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    best = scores.argsort()[::-1][:2]
    if scores[best[0]] < MIN_SCORE:
        return "Not found in the project files."
    return "\n\n".join(f"From {chunks[i][0]}:\n{chunks[i][1]}"
                       for i in best if scores[i] >= MIN_SCORE)


def answer(con, project_id, question):
    q = question.strip().lower()
    documents = con.execute("SELECT file_name, content FROM documents WHERE project_id = %s",
                            (project_id,)).fetchall()
    chunks = con.execute(
        "SELECT d.file_name, c.chunk_text FROM chunks c "
        "JOIN documents d ON d.id = c.document_id WHERE d.project_id = %s ORDER BY c.id",
        (project_id,)).fetchall()
    return (count_answer(q, documents)
            or metric_answer(con, project_id, q)
            or text_answer(chunks, q))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask questions about a stored project.")
    parser.add_argument("project", help="the project name, exactly as ingested")
    args = parser.parse_args()
    with connect(getpass.getpass("PostgreSQL password (typing is hidden): ")) as con:
        row = con.execute("SELECT id FROM projects WHERE name = %s", (args.project,)).fetchone()
        if row is None:
            raise SystemExit(f"No project named '{args.project}'. Check the name.")
        print(f"Ask about {args.project}. Type 'exit' to stop.")
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                print(f"\nBot: {answer(con, row[0], question)}")