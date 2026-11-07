"""Near-duplicate evidence and grouping (Stage 2): listening where heard, a waveform screen for all.

Listening was stopped after the 16 most similar pairs plus two pairs flagged by their file names
(protocol amendment of 1 Nov 2026, made before any classifier was trained). Every listed pair is
also compared sample by sample:
  - both reference clips are high-passed at 100 Hz (zero phase), so that unrelated low-frequency
    rumble does not correlate;
  - the whitened cross-correlation (PHAT) proposes the 5 strongest lags with at least 1 s of
    overlap; lag 0 is always tried;
  - at each lag the Pearson correlation over the overlapping stretch is computed; the highest is
    kept. A pair cut from the same audio scores close to 1 even when the clips start at different
    points. Independent recordings usually score close to 0, but similar impulses (shots, bangs)
    can align and score higher, so a middling score does not establish shared audio.
Evidence per pair, first match wins:
  - "different (listening)": heard as different;
  - "shared audio": overlap correlation of at least STRONG (no pair scores between 0.53 and 0.96);
  - "suspected same session (listening)": heard as a copy, without shared audio;
  - "flagged by waveform screen": not heard, and above the highest overlap correlation among the
    pairs heard as different (a permissive screening rule, not a duplicate detector);
  - "no waveform match detected (not heard)".
The first category and the last are not grouped; the other three are kept for precautionary
grouping (FSC22) or exclusion (ESC-50). Writes results/01_meta/near_dup_waveform.csv,
near_dup_final.csv and a summary."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import audio
from . import config as C
from . import manifest
from .common import now, register, write_csv, write_text

SCRIPT = __file__
HIGHPASS_HZ = 100
MIN_OVERLAP_S = 1.0
N_LAGS = 5
STRONG = 0.9
DIFFERENT, SHARED, SESSION, FLAGGED, NO_MATCH = (
    "different (listening)", "shared audio", "suspected same session (listening)",
    "flagged by waveform screen", "no waveform match detected (not heard)")
GROUPED = [SHARED, SESSION, FLAGGED]


def overlap_match(a, b):
    """(correlation, lag in samples, overlap in samples) of the best-matching stretch; positive
    lag = a starts later in the shared audio than b."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cross = np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n))
    phat = np.abs(np.fft.irfft(cross / (np.abs(cross) + 1e-12), n))
    lags = np.r_[np.arange(0, n // 2), np.arange(-n // 2, 0)]
    ok = (np.abs(lags) <= min(len(a), len(b)) - MIN_OVERLAP_S * C.SR) & (lags != 0)
    best = (-1.0, 0, 0)
    for k in [0] + list(lags[ok][np.argsort(-phat[ok])[:N_LAGS]]):
        x, y = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:len(a) + k], b[-k:])
        n_ov = min(len(x), len(y))
        r = abs(np.corrcoef(x[:n_ov], y[:n_ov])[0, 1])
        if r > best[0]:
            best = (float(r), int(k), n_ov)
    return best


def waveform():
    pairs = pd.read_csv(C.META / "near_dup_pairs.csv", keep_default_na=False)
    m = manifest.load().set_index("uid")
    hp = butter(4, HIGHPASS_HZ, btype="highpass", fs=C.SR, output="sos")
    cache = {}

    def ref(uid):
        if uid not in cache:
            cache[uid] = sosfiltfilt(hp, audio.reference(m.at[uid, "dataset"], m.at[uid, "file"])[0])
        return cache[uid]

    rows = []
    for p in pairs.itertuples():
        r, k, n_ov = overlap_match(ref(p.uid_a), ref(p.uid_b))
        rows.append({"rank": p.rank, "uid_a": p.uid_a, "uid_b": p.uid_b, "overlap_corr": r,
                     "overlap_lag_s": k / C.SR, "overlap_s": n_ov / C.SR})
    df = pd.DataFrame(rows)
    write_csv(C.META / "near_dup_waveform.csv", df)
    register("01_meta/near_dup_waveform.csv", "Waveform match per near-duplicate pair: correlation over the "
             "best-matching overlapping stretch (100 Hz high-pass), its lag and length", SCRIPT, "stage2",
             "protocol 5.1")
    return df


def run():
    pairs = pd.read_csv(C.META / "near_dup_pairs.csv", keep_default_na=False)
    ear = pd.read_csv(C.META / "near_dup_decisions.csv", keep_default_na=False)
    ear = ear.rename(columns={"decision": "ear_decision"})[["uid_a", "uid_b", "ear_decision"]]
    wf = waveform()
    d = (pairs.drop(columns=["decision", "note"]).merge(ear, on=["uid_a", "uid_b"], how="left")
         .merge(wf[["uid_a", "uid_b", "overlap_corr", "overlap_lag_s", "overlap_s"]], on=["uid_a", "uid_b"]))
    d["ear_decision"] = d.ear_decision.fillna("").str.strip().str.lower()
    threshold = float(d.overlap_corr[d.ear_decision == "different"].max())
    d["evidence"] = np.select(
        [d.ear_decision == "different", d.overlap_corr >= STRONG, d.ear_decision == "copy", d.overlap_corr > threshold],
        [DIFFERENT, SHARED, SESSION, FLAGGED], NO_MATCH)
    d["grouped"] = d.evidence.isin(GROUPED)
    write_csv(C.META / "near_dup_final.csv", d)
    register("01_meta/near_dup_decisions.csv", "Listening decisions as saved from the listening page (blank = "
             "not heard)", "listening page (work/listen/index.html)", "stage2", "protocol 5.1")

    heard = d.ear_decision.isin(["copy", "different"])
    g = d[d.grouped]
    lines = [f"Near-duplicate evidence, {now()}",
             f"pairs: {len(d)}; heard: {int(heard.sum())} ({(d.ear_decision == 'copy').sum()} judged copy, "
             f"{(d.ear_decision == 'different').sum()} different); not heard: {int((~heard).sum())}",
             f"shared audio: overlap correlation >= {STRONG}; screening threshold (highest overlap correlation "
             f"among pairs heard as different): {threshold:.3f}",
             *(f"{e}: {(d.evidence == e).sum()}" for e in [SHARED, SESSION, FLAGGED, DIFFERENT, NO_MATCH]),
             f"kept for precautionary grouping or exclusion: {len(g)} (FSC22-FSC22 {(g.pair_type == 'fsc22-fsc22').sum()}, "
             f"FSC22-ESC-50 {(g.pair_type != 'fsc22-fsc22').sum()}); not a count of confirmed copies",
             "", "rank  cosine  overlap  heard      evidence                            pair"]
    for p in g.itertuples():
        lines.append(f"{p.rank:>4}  {p.cosine:.4f}  {p.overlap_corr:.3f}    {p.ear_decision or '-':<9}  {p.evidence:<34}  "
                     f"{p.cls_a} {p.uid_a} ({p.source_a[:40]}) | {p.uid_b} ({p.source_b[:40]})")
    write_text(C.META / "near_dup_final.txt", "\n".join(lines) + "\n")
    register("01_meta/near_dup_final.csv", "Near-duplicate evidence per pair (listening decision, overlap "
             "correlation, evidence category) and whether the pair is grouped or excluded", SCRIPT, "stage2",
             "protocol 5.1")
    register("01_meta/near_dup_final.txt", "Summary of the near-duplicate evidence and grouping", SCRIPT, "stage2",
             "protocol 5.1")
    print("\n".join(lines))
    return d
