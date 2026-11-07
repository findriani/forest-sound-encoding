"""Follow-up of clip-versions that fail the alignment check (Stage 1): genuine time shift, or not?

Each flagged clip-version is made again exactly as in preprocessing (same code, seeds and ffmpeg),
then measured three ways:
  - the waveform lag as in the check;
  - the waveform lag after a 50 Hz zero-phase high-pass of both signals. A shift that disappears is
    a phase change of very low frequencies (for example a codec's DC-rejection filter), not a delay;
  - the lag of the log-mel spectrogram (what the CNN sees), in 10 ms frames, from the correlation of
    the frame-energy envelopes over -5 to +5 frames.
Writes results/02_audio/qc_shifted_followup.csv and a short text summary."""
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import audio
from . import config as C
from . import manifest
from .common import register, write_csv, write_text

SCRIPT = __file__


def frame_lag(a, b, max_lag=5):
    """Lag (frames, positive = b delayed) maximising the correlation of the frame-energy envelopes."""
    ea, eb = a.mean(0) - a.mean(), b.mean(0) - b.mean()
    best, score = 0, -np.inf
    for k in range(-max_lag, max_lag + 1):
        x, y = (ea[:len(ea) - k], eb[k:]) if k >= 0 else (ea[-k:], eb[:len(eb) + k])
        r = np.corrcoef(x, y)[0, 1]
        if r > score:
            best, score = k, r
    return best, score


def run():
    flagged = pd.read_csv(C.RESULTS / "02_audio" / "qc_shifted_clips.csv")
    m = manifest.load().set_index("uid", drop=False)
    hp = butter(4, 50, btype="highpass", fs=C.SR, output="sos")
    rows = []
    for uid, g in flagged.groupby("uid", sort=False):
        ds, file = m.at[uid, "dataset"], m.at[uid, "file"]
        wanted = ["ref"] + list(g.version)
        with tempfile.TemporaryDirectory(dir=C.TMP if C.TMP.exists() else None) as tmp:
            made = {v: x for v, x, _, _ in audio.make_versions(uid, ds, file, wanted, tmp, tmp + "/archive")}
        ref = made["ref"]
        ctx, ref_hp = audio.ref_context(ref), sosfiltfilt(hp, ref)
        ctx_hp = audio.ref_context(ref_hp)
        f, p = audio.psd(ref)
        low = float(p[f < 20].sum() / p.sum())
        lm_ref = audio.logmel(ref)
        for v in g.version:
            x = made[v]
            lag, c0, cp = audio.lag_and_corr(ref, x, ctx)
            lag_hp, c0_hp, cp_hp = audio.lag_and_corr(ref_hp, sosfiltfilt(hp, x), ctx_hp)
            fl, fr = frame_lag(lm_ref, audio.logmel(x))
            rows.append({"uid": uid, "cls": m.at[uid, "cls"], "version": v, "lag": lag, "corr0": c0,
                         "corr_peak": cp, "energy_below_20hz": low, "lag_after_50hz_highpass": lag_hp,
                         "corr0_after_highpass": c0_hp, "corr_peak_after_highpass": cp_hp,
                         "logmel_frame_lag": fl, "logmel_envelope_corr": fr})
    df = pd.DataFrame(rows)
    df["kind"] = np.select(
        [df.logmel_frame_lag != 0,
         (df.lag_after_50hz_highpass.abs() <= 2) | (df.corr_peak_after_highpass - df.corr0_after_highpass < 0.02)],
        ["SHIFT IN SPECTROGRAM", "low-frequency phase only (gone after 50 Hz high-pass)"],
        "sub-frame waveform lag (spectrogram aligned)")
    write_csv(C.RESULTS / "02_audio" / "qc_shifted_followup.csv", df)
    lines = [f"Follow-up of {len(df)} clip-versions failing the alignment check",
             *(f"{k}: {n}" for k, n in df.kind.value_counts().items()),
             f"largest waveform lag: {df.lag.abs().max()} samples ({df.lag.abs().max() / C.SR * 1000:.1f} ms); "
             f"spectrogram frame step: {C.HOP} samples (10 ms)",
             f"log-mel frame lag: {df.logmel_frame_lag.value_counts().to_dict()}"]
    write_text(C.RESULTS / "02_audio" / "qc_shifted_followup.txt", "\n".join(lines) + "\n")
    register("02_audio/qc_shifted_followup.csv", "Alignment follow-up per flagged clip-version: lag before and "
             "after a 50 Hz high-pass, energy below 20 Hz, log-mel frame lag, classification", SCRIPT, "stage1")
    register("02_audio/qc_shifted_followup.txt", "Summary of the alignment follow-up", SCRIPT, "stage1")
    print("\n".join(lines))
    return df
