"""Frozen band-limiting rule (31 Oct 2026, before any model training).

1. Detector: lowest edge >= 2 kHz with a >= 25 dB drop within 500 Hz that never
   recovers (bandwidth_audit.py).
2. Every edge below 16 kHz was inspected on a spectrum plot. Edges judged to be
   tonal false alarms (listed below) are discarded and the detector is re-run
   from 1 kHz above the false edge.
3. A clip is full band when no edge below 19.5 kHz remains."""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch

DS, AUDIT, OUT = sys.argv[1:4]

FALSE_ALARMS = {
    "FSC22": ["22_12252.wav", "21_12154.wav", "21_12157.wav", "21_12161.wav", "21_12156.wav",
              "18_11809.wav", "27_12756.wav"],  # plus Whistling edges below 3 kHz, added below
    "ESC-50": ["1-54918-A-14.wav", "3-71964-A-4.wav", "3-71964-B-4.wav", "3-71964-C-4.wav",
               "5-216213-A-13.wav", "4-202749-A-13.wav", "5-216216-A-13.wav"],
}


def load(b):
    sr, x = wavfile.read(io.BytesIO(b))
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    x = np.asarray(x, dtype=np.float64)
    return sr, (x.mean(1) if x.ndim > 1 else x)


def cutoff_hz(sr, x, start=2000.0, drop_db=25.0, width=500.0, step=100.0):
    f, p = welch(x, sr, nperseg=8192)
    db = 10 * np.log10(p + 1e-30)
    edges = np.arange(0, sr / 2, step)
    idx = np.digitize(f, edges) - 1
    b = np.array([db[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges))])
    k = int(width / step)
    for i in range(int(start / step), len(b) - k - 1):
        below, above = np.nanmean(b[i - k:i]), np.nanmean(b[i:i + k])
        if below - above >= drop_db and np.nanmax(b[i:]) < below - drop_db / 2:
            return float(edges[i])
    return None


a = pd.read_csv(AUDIT)
a = a[a.file != "8_10811.wav"].copy()
fa = set(FALSE_ALARMS["FSC22"]) | set(a[(a.dataset == "FSC22") & (a.cls == "Whistling") & (a.cutoff_hz < 3000)].file)
fa |= set(FALSE_ALARMS["ESC-50"])
print("false alarms:", a.file.isin(fa).groupby(a.dataset).sum().to_dict())

zips = {"FSC22": zipfile.ZipFile(os.path.join(DS, "FSC22.zip")),
        "ESC-50": zipfile.ZipFile(os.path.join(DS, "ESC-50", "ESC-50-master.zip"))}
maps = {k: {os.path.basename(n): n for n in z.namelist() if n.endswith(".wav")} for k, z in zips.items()}
a["cutoff_final"] = a.cutoff_hz
for i, r in a[a.file.isin(fa)].iterrows():
    sr, x = load(zips[r.dataset].read(maps[r.dataset][r.file]))
    a.at[i, "cutoff_final"] = cutoff_hz(sr, x, start=r.cutoff_hz + 1000)
    print(f"{r.dataset} {r.cls} {r.file}: {r.cutoff_hz:.0f} -> {a.at[i, 'cutoff_final']}")

c = a.cutoff_final.fillna(99999)
a["band_final"] = pd.cut(c, [0, 8000, 14500, 19500, 1e9], right=False,
                         labels=["<8k", "8-14.5k", "14.5-19.5k", "full"])
a.to_csv(OUT, index=False)
print(pd.crosstab(a.dataset, a.band_final, margins=True))
fs = a[(a.dataset == "FSC22") & (a.band_final != "full")]
print("FSC22 band-limited by class:", fs.cls.value_counts().to_dict())
print("FSC22 below 14.5k by class:", fs[fs.band_final.isin(["<8k", "8-14.5k"])].cls.value_counts().to_dict())
e = a[a.dataset == "ESC-50"]
print("ESC-50 full band by class:", e[e.band_final == "full"].cls.value_counts().to_dict())
print("ESC-50 full band by group:", e[e.band_final == "full"].group.value_counts().to_dict())
