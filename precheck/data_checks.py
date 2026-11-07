"""Pre-experiment data checks for the FSC22 reference set and the retained
ESC-50 clips: clip length, digital padding, clipping, stereo downmix loss,
level against the 8-bit noise floor, and high-frequency energy share."""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch
from scipy.stats import spearmanr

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
# TPDF-dithered 8-bit noise: RMS = LSB / 2 with LSB = 2 / 256 of full scale
FLOOR_8BIT = 20 * np.log10(1 / 256)


def load(b):
    sr, x = wavfile.read(io.BytesIO(b))
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x - 128) / 128.0
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return sr, x


def describe(sr, x):
    m = x.mean(1)
    n = len(m)
    r = {"dur_s": n / sr,
         "rms_dbfs": 20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-12),
         "peak_dbfs": 20 * np.log10(np.max(np.abs(m)) + 1e-12),
         "clip_samples": int(np.sum(np.abs(x) >= 0.999))}
    z = np.abs(m) < 2 ** -15  # rounds to zero at 16-bit
    r["zero_frac"] = z.mean()
    r["pad_s"] = ((np.argmax(~z) + np.argmax(~z[::-1])) / sr) if (~z).any() else n / sr
    if x.shape[1] >= 2:
        r["downmix_db"] = 10 * np.log10((np.mean(m ** 2) + 1e-20) / (np.mean(x ** 2) + 1e-20))
    else:
        r["downmix_db"] = np.nan
    f, p = welch(m, sr, nperseg=4096)
    band = (f >= 20) & (f <= 22050)
    tot = p[band].sum()
    for lo in (4000, 8000, 16000):
        r[f"hf{lo // 1000}k"] = p[band & (f >= lo)].sum() / tot if tot > 0 else np.nan
    return r


rows = []
inv = pd.read_csv(os.path.join(TMP, "fsc22_inventory.csv"))
ref = inv[~inv["Class Name"].isin(["Handsaw", "Chainsaw"]) & (inv.sr >= 44100)
          & (inv["Dataset File Name"] != "8_10811.wav")]
fz = zipfile.ZipFile(os.path.join(DS, "FSC22.zip"))
fmap = {os.path.basename(n): n for n in fz.namelist()}
for name, cls, bits in zip(ref["Dataset File Name"], ref["Class Name"], ref["bits"]):
    sr, x = load(fz.read(fmap[name]))
    c = "Chop" if cls in ("Axe", "WoodChop") else cls
    rows.append({"dataset": "FSC22", "cls": c, "group": GROUP.get(cls, "human"), "file": name,
                 "sr": sr, "ch": x.shape[1], "bits": bits, **describe(sr, x)})

esc = pd.read_csv(os.path.join(TMP, "esc50_meta.csv"))
fsc_ids = set(inv["Source File Name"].astype(str).str.extract(r"^(\d+)")[0].dropna())
esc = esc[esc.category.isin(ESC_MAP) & ~esc.src_file.astype(str).isin(fsc_ids)]
ez = zipfile.ZipFile(os.path.join(DS, "ESC-50", "ESC-50-master.zip"))
for fn, cat in zip(esc.filename, esc.category):
    sr, x = load(ez.read("ESC-50-master/audio/" + fn))
    c = ESC_MAP[cat]
    rows.append({"dataset": "ESC-50", "cls": c, "group": GROUP.get(c, "human"), "file": fn,
                 "sr": sr, "ch": x.shape[1], "bits": 16, **describe(sr, x)})

d = pd.DataFrame(rows)
d["snr8_db"] = d.rms_dbfs - FLOOR_8BIT
d.to_csv(OUT, index=False)

for ds, g in d.groupby("dataset", sort=False):
    print(f"\n== {ds}: {len(g)} clips")
    print("length not 5.00 s:", int(((g.dur_s - 5).abs() > 0.01).sum()),
          "| lengths:", g.dur_s.round(2).value_counts().head(6).to_dict())
    print("digital padding > 0.5 s:", int((g.pad_s > 0.5).sum()), "| > 2.5 s:", int((g.pad_s > 2.5).sum()))
    print("clipped (>= 10 full-scale samples):", int((g.clip_samples >= 10).sum()))
    st = g[g.ch >= 2]
    print("multichannel:", len(st), "| downmix loss < -3 dB:", int((st.downmix_db < -3).sum()),
          "| < -6 dB:", int((st.downmix_db < -6).sum()))
    print("bits:", g.bits.value_counts().to_dict())
    print(f"RMS < -40 dBFS (8-bit SNR < 8 dB): {int((g.rms_dbfs < -40).sum())} "
          f"| < -48 dBFS (below 8-bit floor): {int((g.rms_dbfs < -48).sum())}")
    t = g.groupby(["group", "cls"]).agg(
        n=("file", "size"), rms=("rms_dbfs", "median"),
        quiet=("rms_dbfs", lambda s: (s < -40).mean() * 100),
        hf4=("hf4k", "median"), hf8=("hf8k", "median"), hf16=("hf16k", "median"),
        pad=("pad_s", lambda s: int((s > 0.5).sum())),
        clip=("clip_samples", lambda s: int((s >= 10).sum()))).reset_index()
    print("\n| Group | Class | Clips | Median RMS dBFS | % below -40 dBFS | Median % energy >4k | >8k | >16k | Padded >0.5 s | Clipped |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in t.itertuples():
        print(f"| {r.group} | {r.cls} | {r.n} | {r.rms:.1f} | {r.quiet:.0f} | {r.hf4 * 100:.1f} | "
              f"{r.hf8 * 100:.2f} | {r.hf16 * 100:.3f} | {r.pad} | {r.clip} |")
    for col in ("hf4", "hf8"):
        rc = spearmanr(t[col], t.rms)
        rk = spearmanr(g[col + "k"], g.rms_dbfs)
        print(f"Spearman {col} vs RMS: classes rho={rc.statistic:.2f} (p={rc.pvalue:.3f}), "
              f"clips rho={rk.statistic:.2f}")

shared = sorted(set(ESC_MAP.values()))
cmp = d[d.cls.isin(shared)].groupby(["cls", "dataset"]).agg(
    rms=("rms_dbfs", "median"), hf8=("hf8k", "median"), pad=("pad_s", lambda s: (s > 0.5).mean() * 100)).unstack()
print("\n| Class | RMS FSC22 | RMS ESC-50 | % >8k FSC22 | % >8k ESC-50 | % padded FSC22 | % padded ESC-50 |")
print("|---|---|---|---|---|---|---|")
for c, r in cmp.iterrows():
    print(f"| {c} | {r[('rms', 'FSC22')]:.1f} | {r[('rms', 'ESC-50')]:.1f} | {r[('hf8', 'FSC22')] * 100:.2f} | "
          f"{r[('hf8', 'ESC-50')] * 100:.2f} | {r[('pad', 'FSC22')]:.0f} | {r[('pad', 'ESC-50')]:.0f} |")
