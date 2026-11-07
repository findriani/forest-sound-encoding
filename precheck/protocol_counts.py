"""Exact counts for the protocol document's data tables."""
import os
import re

import pandas as pd

TMP = os.environ["TEMP"]
HERE = os.path.dirname(os.path.abspath(__file__))

GROUP = {c: "animal" for c in ["BirdChirping", "WingFlaping", "Insect", "Frog", "Lion", "WolfHowl", "Squirrel"]}
GROUP.update({c: "environment" for c in ["Fire", "Rain", "Thunderstorm", "WaterDrops", "Wind", "Silence"]})


def recording_id(name):
    stem = os.path.splitext(str(name))[0].strip()
    m = re.match(r"^(\d+)", stem)
    if m:
        return m.group(1)
    return re.sub(r"(\s*\(\d+\)|-\d+)$", "", stem).lower()


inv = pd.read_csv(os.path.join(TMP, "fsc22_inventory.csv"))
inv["rec"] = inv["Source File Name"].map(recording_id)
inv["cls"] = inv["Class Name"].replace({"Axe": "Chop", "WoodChop": "Chop"})
inv["group"] = inv["Class Name"].map(GROUP).fillna("human")

print("FSC22 total:", len(inv), "recordings:", inv.rec.nunique())
s1 = inv[~inv["Class Name"].isin(["Handsaw", "Chainsaw"])]
s2 = s1[s1.sr >= 44100]
s3 = s2[s2["Dataset File Name"] != "8_10811.wav"]
for name, d in [("after dropping Handsaw/Chainsaw", s1), ("after <44.1 kHz removal", s2), ("after duplicate removal", s3)]:
    print(f"{name}: clips {len(d)}, recordings {d.rec.nunique()}, classes {d.cls.nunique()}")

print("\n| Group | Classes | Clips | Recordings |")
print("|---|---|---|---|")
for g, d in s3.groupby("group"):
    print(f"| {g} | {d.cls.nunique()} | {len(d)} | {d.rec.nunique()} |")

print("\n| Group | Class | Clips | Recordings |")
print("|---|---|---|---|")
per = s3.groupby(["group", "cls"]).agg(clips=("rec", "size"), recs=("rec", "nunique")).reset_index()
for r in per.itertuples():
    print(f"| {r.group} | {r.cls} | {r.clips} | {r.recs} |")

audit = pd.read_csv(os.path.join(HERE, "bandwidth_audit.csv"))
fa = audit[(audit.dataset == "FSC22") & (audit.file != "8_10811.wav")]
print("\nFSC22 flagged cutoff <16 kHz:", int((fa.cutoff_hz < 16000).sum()))

esc = pd.read_csv(os.path.join(TMP, "esc50_meta.csv"))
fsc_ids = set(inv["Source File Name"].astype(str).str.extract(r"^(\d+)")[0].dropna())
ESC_MAP = {"chirping_birds": "BirdChirping", "crickets": "Insect", "frog": "Frog",
           "crackling_fire": "Fire", "rain": "Rain", "thunderstorm": "Thunderstorm",
           "water_drops": "WaterDrops", "wind": "Wind", "helicopter": "Helicopter",
           "engine": "VehicleEngine", "fireworks": "Firework", "footsteps": "Footsteps",
           "clapping": "Clapping"}
e = esc[esc.category.isin(ESC_MAP)].copy()
e["shared"] = e.src_file.astype(str).isin(fsc_ids)
ea = audit[audit.dataset == "ESC-50"][["file", "band"]]
e = e.merge(ea, left_on="filename", right_on="file", how="left")
print("\n| ESC-50 class | FSC22 class | Group | Clips | Shared with FSC22 (removed) | Retained | Retained recordings | Full band (primary) |")
print("|---|---|---|---|---|---|---|---|")
for cat, d in e.groupby("category", sort=False):
    fsc = ESC_MAP[cat]
    kept = d[~d.shared]
    print(f"| {cat} | {fsc} | {GROUP.get(fsc, 'human')} | {len(d)} | {int(d.shared.sum())} | {len(kept)} | {kept.src_file.nunique()} | {int((kept.band == 'full').sum())} |")
kept = e[~e.shared]
print(f"| **Total** | | | {len(e)} | {int(e.shared.sum())} | {len(kept)} | {kept.src_file.nunique()} | {int((kept.band == 'full').sum())} |")

try:
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    worst = None
    for k, (_, te) in enumerate(sgk.split(s3, s3.cls, s3.rec)):
        t = s3.iloc[te]
        r = t.groupby("cls").rec.nunique().reindex(sorted(s3.cls.unique()), fill_value=0)
        print(f"fold {k}: clips {len(t)}, classes missing {int((r == 0).sum())}, min recordings per class {r.min()} ({r.idxmin()})")
except ImportError:
    print("sklearn not installed; fold check skipped")
