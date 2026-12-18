import csv
import io
from datetime import date


def _rows(text):
    return list(csv.DictReader(io.StringIO(text))) if text else []


def _number(value):
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def health(files):
    """Works out overdue tasks, spend against plan and milestone slippage from a project's files."""
    status_rows = _rows(files.get("status.csv", ""))
    status_date = date.fromisoformat(status_rows[0]["status_date"].strip()) if status_rows else None
    status_month = status_date.strftime("%Y-%m") if status_date else None

    overdue = []
    if status_date:
        for t in _rows(files.get("tasks.csv", "")):
            due = (t.get("due_date") or "").strip()
            if due and t.get("status", "").strip().lower() != "done" and date.fromisoformat(due) < status_date:
                overdue.append({"task": t.get("task", ""), "assignee": t.get("assignee", ""),
                                "due": due, "status": t.get("status", "")})

    months, planned, actual = [], 0.0, 0.0
    if status_month:
        for r in _rows(files.get("costs.csv", "")):
            month = r["month"].strip()
            if month > status_month:
                continue
            p = _number(r.get("planned_uah")) or 0.0
            a = _number(r.get("actual_uah"))
            planned += p
            actual += a or 0.0
            months.append({"month": month, "planned": p, "actual": a})

    milestones = []
    for m in _rows(files.get("milestones.csv", "")):
        due = date.fromisoformat(m["due_date"].strip())
        forecast = date.fromisoformat(m["forecast_date"].strip())
        slip = (forecast - due).days
        flag = "On track" if slip <= 0 else "At risk" if slip <= 14 else "Late"
        milestones.append({"milestone": m["milestone"], "due": due.isoformat(),
                           "forecast": forecast.isoformat(), "slip (days)": slip, "flag": flag})

    return {"status_date": status_date, "overdue": overdue, "planned": planned,
            "actual": actual, "months": months, "milestones": milestones}