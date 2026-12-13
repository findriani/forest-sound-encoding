"""Storage decision table: measured storage and verdicts per recording setting (Table 3).

Reads 02_audio/storage.csv and 06_metrics/verdicts.csv and writes
06_metrics/storage_decision_table.csv. No model is run. The results folder is results/, or
SH_RESULTS if it is set.
Each verdict cell lists the sound groups for which the setting was "Acceptable":
"all", a subset of A (animal), E (environmental), H (human activity), or "none".
CNN verdicts are those of verdicts.csv (seed 1).
"""
import csv
import os
from pathlib import Path

ROOT = Path(os.environ.get("SH_RESULTS") or Path(__file__).resolve().parents[1] / "results")
GROUPS = {"animal": "A", "environment": "E", "human": "H"}
COLUMNS = [("clap", "A"), ("clap", "B"), ("cnn", "A"), ("cnn", "B")]


def read(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    storage = read("02_audio/storage.csv")
    verdicts = {(r["model"], r["scenario"], r["setting"], r["group"]): r["verdict"]
                for r in read("06_metrics/verdicts.csv")}
    ref_mb = next(float(r["encoded_mb_per_hour"]) for r in storage if r["version"] == "ref")
    rows = []
    for r in storage:
        if r["version"] == "pcm8_bestgain":
            continue  # supplementary best-case setting, not available on a recorder
        mb = float(r["encoded_mb_per_hour"])
        row = {"setting": r["version"], "label": r["label"], "mb_per_hour": f"{mb:.1f}",
               "percent_of_reference": f"{100 * mb / ref_mb:.1f}",
               "days_32gb": f"{float(r['encoded_days_32gb']):.1f}"}
        for model, scenario in COLUMNS:
            if r["version"] == "ref":
                cell = "reference"
            else:
                ok = [short for group, short in GROUPS.items()
                      if verdicts[(model, scenario, r["version"], group)] == "Acceptable"]
                cell = "all" if len(ok) == 3 else " ".join(ok) or "none"
            row[f"{model}_{scenario}"] = cell
        rows.append(row)
    out = ROOT / "06_metrics" / "storage_decision_table.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out.name} ({len(rows)} rows)")
    for row in sorted(rows, key=lambda x: -float(x["mb_per_hour"])):
        print(" | ".join(row.values()))


if __name__ == "__main__":
    main()
