import argparse
import csv
import getpass
import io
import zipfile
from pathlib import Path

import psycopg

TEXT_TYPES = {".md", ".txt", ".csv"}
MAX_CHARS = 800  # a text chunk is about one paragraph, up to this length


def read_project(source):
    """Returns {file name: text} for a folder or a zip file."""
    source = Path(source)
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            return {name: archive.read(name).decode("utf-8-sig", errors="replace")
                    for name in archive.namelist()
                    if not name.endswith("/") and Path(name).suffix.lower() in TEXT_TYPES}
    return {path.relative_to(source).as_posix():
            path.read_text(encoding="utf-8-sig", errors="replace")
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in TEXT_TYPES}


def split_text(text):
    """Splits text into chunks of whole paragraphs, each up to MAX_CHARS long."""
    chunks, current = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) > MAX_CHARS:
            chunks.append(current)
            current = ""
        current = (current + "\n\n" + para).strip()
    if current:
        chunks.append(current)
    return chunks


def csv_rows_as_text(file_name, text):
    """Turns each CSV row into one readable line, so questions like 'how many open tasks?' can be answered."""
    lines = []
    for row in csv.DictReader(io.StringIO(text)):
        if any(row.values()):
            fields = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
            lines.append(f"[{file_name}] {fields}")
    return lines


def connect(password, host="localhost", port=5432, dbname="project_intel",
            user="postgres", sslmode="prefer"):
    return psycopg.connect(host=host, port=port, dbname=dbname, user=user,
                           password=password, sslmode=sslmode)


def ingest(source, name, password, **db_options):
    files = read_project(source)
    if not files:
        raise SystemExit("No readable text or CSV files were found in this project.")

    readme = next((text for file, text in files.items() if file.lower().endswith("readme.md")), "")
    summary = " ".join(readme.split())[:400]
    metrics_text = files.get("metrics.csv", "")
    metrics = next(csv.DictReader(io.StringIO(metrics_text)), {}) if metrics_text else {}

    with connect(password, **db_options) as con:
        # Re-ingesting a project replaces its old copy
        con.execute("DELETE FROM projects WHERE name = %s", (name,))
        project_id = con.execute(
            "INSERT INTO projects (name, kind, summary) VALUES (%s, 'uploaded', %s) RETURNING id",
            (name, summary)).fetchone()[0]

        chunk_count = 0
        for file_name, text in files.items():
            doc_id = con.execute(
                "INSERT INTO documents (project_id, file_name, content) VALUES (%s, %s, %s) RETURNING id",
                (project_id, file_name, text)).fetchone()[0]
            if file_name.endswith(".csv"):
                pieces = csv_rows_as_text(file_name, text)
            else:
                pieces = split_text(text)
            for piece in pieces:
                con.execute("INSERT INTO chunks (document_id, chunk_text) VALUES (%s, %s)",
                            (doc_id, piece))
            chunk_count += len(pieces)

        for key, value in metrics.items():
            con.execute("INSERT INTO project_metrics (project_id, metric, value) VALUES (%s, %s, %s)",
                        (project_id, key, value))

    print(f"Ingested '{name}': {len(files)} files, {chunk_count} searchable pieces, "
          f"{len(metrics)} measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Store a project in the database.")
    parser.add_argument("source", help="a project folder or a .zip file")
    parser.add_argument("--name", required=True, help="the project's name")
    args = parser.parse_args()
    ingest(args.source, args.name, getpass.getpass("PostgreSQL password (typing is hidden): "))