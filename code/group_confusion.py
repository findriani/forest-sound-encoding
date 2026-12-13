"""Sound-group confusion (animal, environment, human) from the saved out-of-fold predictions (Figure 4).

No model is run or refitted: each predicted class is mapped to its sound group and counted against
the group of the true class. CNN rows use seed 1, as the verdicts do. Scenario A, plus the reference
condition.

Run:  python code/group_confusion.py
The results folder is results/, or SH_RESULTS if it is set.
"""
import csv
import lzma
import os
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("SH_RESULTS") or Path(__file__).resolve().parents[1] / "results")
GROUPS = {
    "animal": ["BirdChirping", "Frog", "Insect", "Lion", "Squirrel", "WingFlaping", "WolfHowl"],
    "environment": ["Fire", "Rain", "Silence", "Thunderstorm", "WaterDrops", "Wind"],
    "human": ["Chop", "Clapping", "Firework", "Footsteps", "Generator", "Gunshot", "Helicopter", "Speaking",
              "TreeFalling", "VehicleEngine", "Whistling"],
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
CONDITIONS = [("ref", "reference"), ("sr32k", "A"), ("pcm8", "A")]
MODELS = [("cnn", "1", "predictions_fsc22_cnn.csv"), ("clap", "", "predictions_fsc22_clap.csv")]


def open_predictions(name):
    """Open a prediction file, which may be stored compressed (.csv.xz)."""
    plain = ROOT / "05_predictions" / name
    if plain.is_file():
        return open(plain, encoding="utf-8", newline="")
    packed = plain.with_name(name + ".xz")
    if packed.is_file():
        return lzma.open(packed, "rt", encoding="utf-8", newline="")
    raise SystemExit(f"{name} not found in {plain.parent}")


def main():
    rows = []
    for model, seed, name in MODELS:
        counts = Counter()
        with open_predictions(name) as f:
            for r in csv.DictReader(f):
                if r["model"] != model or r["seed"] != seed:
                    continue
                if (r["test_version"], r["scenario"]) not in CONDITIONS:
                    continue
                counts[r["test_version"], GROUP_OF[r["cls"]], GROUP_OF[r["pred"]]] += 1
        for setting, scenario in CONDITIONS:
            for true in GROUPS:
                total = sum(counts[setting, true, p] for p in GROUPS)
                for pred in GROUPS:
                    n = counts[setting, true, pred]
                    rows.append([model, seed, scenario, setting, true, pred, n, total, n / total])
    out = ROOT / "06_metrics" / "group_confusion.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "scenario", "setting", "true_group", "predicted_group", "clips",
                    "true_group_clips", "share"])
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
