"""Small-multiple spectra of FSC22 reference clips whose detected cutoff is
below 16 kHz, to tell real band-limiting from natural roll-off."""
import io
import os
import sys
import zipfile

import matplotlib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DS, AUDIT, OUTDIR = sys.argv[1:4]
WHICH = sys.argv[4] if len(sys.argv) > 4 else "FSC22"


def load(b):
    sr, x = wavfile.read(io.BytesIO(b))
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    x = np.asarray(x, dtype=np.float64)
    return sr, (x.mean(1) if x.ndim > 1 else x)


a = pd.read_csv(AUDIT)
f = a[(a.dataset == WHICH) & (a.file != "8_10811.wav") & (a.cutoff_hz < 16000)]
f = f.sort_values(["cls", "cutoff_hz"]).reset_index(drop=True)
zpath = os.path.join(DS, "FSC22.zip") if WHICH == "FSC22" else os.path.join(DS, "ESC-50", "ESC-50-master.zip")
fz = zipfile.ZipFile(zpath)
fmap = {os.path.basename(n): n for n in fz.namelist() if n.endswith(".wav")}

rows = []
per = 24
for s in range(0, len(f), per):
    chunk = f.iloc[s:s + per]
    fig, axes = plt.subplots(4, 6, figsize=(18, 10), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, chunk.itertuples()):
        sr, x = load(fz.read(fmap[r.file]))
        fr, p = welch(x, sr, nperseg=8192)
        db = 10 * np.log10(p + 1e-30)
        db -= db.max()
        keep = fr <= 22050
        ax.plot(fr[keep] / 1000, db[keep], lw=0.6)
        ax.axvline(r.cutoff_hz / 1000, color="r", lw=0.8)
        ax.set_ylim(-130, 5)
        ax.set_title(f"{s + chunk.index.get_loc(r.Index) + 1}. {r.cls} {r.file} {r.sr // 1000}k cut {r.cutoff_hz / 1000:.1f}k", fontsize=8)
        c = r.cutoff_hz
        below = db[(fr >= c - 300) & (fr < c)].mean()
        above = db[(fr > c) & (fr <= c + 300)].mean()
        rows.append((r.cls, r.file, r.sr, c, below - above))
    for ax in axes.flat[len(chunk):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, f"flagged_{WHICH}_{s // per + 1}.png"), dpi=85)
    plt.close(fig)

st = pd.DataFrame(rows, columns=["cls", "file", "sr", "cutoff_hz", "drop300_db"])
st.to_csv(os.path.join(OUTDIR, f"flagged_steepness_{WHICH}.csv"), index=False)
print(st.groupby("cls").agg(n=("file", "size"), median_cut=("cutoff_hz", "median"),
                            median_drop=("drop300_db", "median"), steep=("drop300_db", lambda v: int((v >= 30).sum()))))
