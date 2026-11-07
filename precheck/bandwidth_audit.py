"""Audit band-limiting (steep spectral cutoffs) and exact duplicates in the
FSC22 reference set and the ESC-50 external test classes."""
import hashlib
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch

DS = sys.argv[1]
OUT = sys.argv[2]
TMP = os.environ["TEMP"]

GROUP = {c: "animal" for c in ["BirdChirping", "WingFlaping", "Insect", "Frog", "Lion", "WolfHowl", "Squirrel"]}
GROUP.update({c: "environment" for c in ["Fire", "Rain", "Thunderstorm", "WaterDrops", "Wind", "Silence"]})
ESC_MAP = {"chirping_birds": "BirdChirping", "crickets": "Insect", "frog": "Frog",
           "crackling_fire": "Fire", "rain": "Rain", "thunderstorm": "Thunderstorm",
           "water_drops": "WaterDrops", "wind": "Wind", "helicopter": "Helicopter",
           "engine": "VehicleEngine", "fireworks": "Firework", "footsteps": "Footsteps",
           "clapping": "Clapping"}


def load(b):
    sr, x = wavfile.read(io.BytesIO(b))
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x - 128) / 128.0
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    return sr, x


def cutoff_hz(sr, x, drop_db=25.0, width=500.0, step=100.0):
    """Lowest frequency >= 2 kHz where the spectrum falls by >= drop_db within
    `width` Hz and never climbs back; None if there is no such edge."""
    f, p = welch(x, sr, nperseg=8192)
    db = 10 * np.log10(p + 1e-30)
    edges = np.arange(0, sr / 2, step)
    idx = np.digitize(f, edges) - 1
    b = np.array([db[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges))])
    k = int(width / step)
    for i in range(int(2000 / step), len(b) - k - 1):
        below, above = np.nanmean(b[i - k:i]), np.nanmean(b[i:i + k])
        if below - above >= drop_db and np.nanmax(b[i:]) < below - drop_db / 2:
            return float(edges[i])
    return None


def band(c):
    if c is None or c >= 19500:
        return "full (>=19.5k)"
    if c >= 15500:
        return "15.5-19.5k"
    if c >= 10000:
        return "10-15.5k"
    return "<10k"


rows = []
meta = pd.read_csv(os.path.join(TMP, "fsc22_inventory.csv"))
meta = meta[~meta["Class Name"].isin(["Handsaw", "Chainsaw"]) & (meta.sr >= 44100)]
fz = zipfile.ZipFile(os.path.join(DS, "FSC22.zip"))
fmap = {os.path.basename(n): n for n in fz.namelist()}
for r in meta.itertuples():
    sr, x = load(fz.read(fmap[r._1]))
    cls = "Chop" if r._3 in ("Axe", "WoodChop") else r._3
    h = hashlib.md5(np.round(x * 32767).astype(np.int16).tobytes()).hexdigest()
    rows.append(("FSC22", cls, GROUP.get(r._3, "human"), r._1, r._2, sr, cutoff_hz(sr, x), h))

esc = pd.read_csv(os.path.join(TMP, "esc50_meta.csv"))
fsc_ids = set(pd.read_csv(os.path.join(TMP, "fsc22_meta.csv"))["Source File Name"].astype(str).str.extract(r"^(\d+)")[0].dropna())
esc = esc[esc.category.isin(ESC_MAP) & ~esc.src_file.astype(str).isin(fsc_ids)]
ez = zipfile.ZipFile(os.path.join(DS, "ESC-50", "ESC-50-master.zip"))
for r in esc.itertuples():
    sr, x = load(ez.read("ESC-50-master/audio/" + r.filename))
    cls = ESC_MAP[r.category]
    h = hashlib.md5(np.round(x * 32767).astype(np.int16).tobytes()).hexdigest()
    rows.append(("ESC-50", cls, GROUP.get(cls, "human"), r.filename, str(r.src_file), sr, cutoff_hz(sr, x), h))

d = pd.DataFrame(rows, columns=["dataset", "cls", "group", "file", "source", "sr", "cutoff_hz", "md5"])
d["band"] = d.cutoff_hz.map(band)
d.to_csv(OUT, index=False)

order = ["full (>=19.5k)", "15.5-19.5k", "10-15.5k", "<10k"]
for ds, g in d.groupby("dataset"):
    print(f"\n== {ds}: {len(g)} clips, share by detected cutoff (%)")
    t = pd.crosstab(g.group, g.band, normalize="index").reindex(columns=order, fill_value=0) * 100
    print(t.round(0).astype(int).to_string())
    c = pd.crosstab(g.cls, g.band, normalize="index").reindex(columns=order, fill_value=0) * 100
    lim = c[c["full (>=19.5k)"] < 70].round(0).astype(int)
    print(f"-- classes with <70% full-band clips ({len(lim)}):")
    print(lim.to_string() if len(lim) else "   none")

dup = d[d.duplicated("md5", keep=False)].sort_values("md5")
print(f"\n== exact duplicate audio: {dup.md5.nunique()} groups, {len(dup)} clips")
if len(dup):
    print(dup[["dataset", "cls", "file", "source"]].head(30).to_string(index=False))
