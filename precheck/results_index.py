"""Keep results/INDEX.csv: one row per result file with its description,
row count, producing script (and SHA-256), date, stage and paper use."""
import csv
import datetime as dt
import hashlib
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
INDEX = os.path.join(ROOT, "INDEX.csv")
FIELDS = ["path", "description", "rows", "script", "script_sha256", "date", "stage", "used_in"]


def sha256(path):
    if not path or not os.path.isfile(path):
        return ""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def register(rel, description, script="", stage="", used_in=""):
    """Add or replace the INDEX.csv row for results/<rel>."""
    full = os.path.join(ROOT, rel)
    rows = ""
    if rel.endswith(".csv"):
        with open(full, encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
    entry = {"path": rel.replace(os.sep, "/"), "description": description, "rows": rows,
             "script": os.path.basename(script) if os.path.isfile(script) else script,
             "script_sha256": sha256(script),
             "date": dt.date.fromtimestamp(os.path.getmtime(full)).isoformat(),
             "stage": stage, "used_in": used_in}
    table = []
    if os.path.isfile(INDEX):
        with open(INDEX, encoding="utf-8", newline="") as f:
            table = [r for r in csv.DictReader(f) if r["path"] != entry["path"]]
    table.append(entry)
    table.sort(key=lambda r: r["path"])
    with open(INDEX, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(table)
