"""Reference audio, the reduced versions, log-mel features and per-clip measures.

Every version is returned at 44.1 kHz, exactly 5 s, as float64. Random dither is
seeded per clip and version, so redoing a clip gives identical audio."""
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import soxr
from scipy.io import wavfile
from scipy.signal import fftconvolve, firwin, welch

from . import config as C
from .common import rng_of

_ZIPS = {}
_FIR = None
_MEL = None


# ---------- loading ----------

def _zip(ds):
    if ds not in _ZIPS:
        path = C.DATA / C.ZIPS[ds]
        if not path.is_file():
            path = C.DATA / "ESC-50" / C.ZIPS[ds]
        z = zipfile.ZipFile(path)
        _ZIPS[ds] = (z, {n.rsplit("/", 1)[-1]: n for n in z.namelist() if n.lower().endswith(".wav")})
    return _ZIPS[ds]


def read_wav(ds, file):
    """Return (sample rate, float64 array [samples, channels]) scaled to [-1, 1)."""
    import io
    z, names = _zip(ds)
    sr, x = wavfile.read(io.BytesIO(z.read(names[file])))
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128.0
    x = np.asarray(x, dtype=np.float64)
    return sr, (x[:, None] if x.ndim == 1 else x)


def to_mono(x):
    """Average the channels, unless averaging loses more than 6 dB; then keep the louder channel."""
    if x.shape[1] == 1:
        return x[:, 0], "mono", np.nan
    m = x.mean(1)
    loss = 10 * np.log10((np.mean(m ** 2) + 1e-20) / (np.mean(x ** 2) + 1e-20))
    if loss < C.DOWNMIX_LOUDER_DB:
        k = int(np.argmax(np.mean(x ** 2, 0)))
        return x[:, k], f"louder channel ({k})", loss
    return m, "mean", loss


def resample(x, a, b):
    return x if a == b else soxr.resample(x, a, b, quality="VHQ")


def fit(x, n=C.N):
    x = np.asarray(x, dtype=np.float64)
    return np.pad(x, (0, n - len(x))) if len(x) < n else x[:n]


def q16(x):
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)


def reference(ds, file):
    """Mono, 44.1 kHz, 5 s, quantised to 16 bits (no dither). Returns (ref float64, ref int16, info)."""
    sr, x = read_wav(ds, file)
    m, rule, loss = to_mono(x)
    r16 = q16(fit(resample(m, sr, C.SR)))
    return r16 / 32768.0, r16, {"native_sr": sr, "downmix": rule, "downmix_loss_db": loss}


# ---------- versions ----------

def rate_version(ref, rate):
    """Down to `rate` (stored 16-bit) and back up to 44.1 kHz."""
    low = q16(resample(ref, C.SR, rate))
    return fit(resample(low / 32768.0, rate, C.SR)), low


def pcm8(ref, uid, version, gain=1.0):
    """8-bit with TPDF dither. gain > 1 scales the clip up before quantising and back afterwards."""
    rng = rng_of(uid, version)
    d = rng.random(len(ref)) - rng.random(len(ref))
    q = np.clip(np.round(ref * gain * 128 + d), -128, 127)
    return q / 128.0 / gain, (q + 128).astype(np.uint8)


def lowpass(ref):
    global _FIR
    if _FIR is None:
        _FIR = firwin(2047, C.LOWPASS_HZ, window=("kaiser", 10.0), fs=C.SR)
    return fftconvolve(ref, _FIR, mode="same")


def ffmpeg(*args):
    subprocess.run([C.FFMPEG, "-nostdin", "-hide_banner", "-v", "error", "-y", *map(str, args)],
                   check=True, capture_output=True)


def read_float(path):
    sr, y = wavfile.read(path)
    y = np.asarray(y, dtype=np.float64)
    return sr, (y.mean(1) if y.ndim > 1 else y)


def codec(ref, r16, codec_name, kbps, tmp):
    """Encode to a real file (so ffmpeg writes gapless/pre-skip information), decode to float32.
    Returns (44.1 kHz version, encoded file path, decoded length at the decoder's rate)."""
    tmp = Path(tmp)
    if codec_name == "mp3":
        src = tmp / "ref16.wav"
        if not src.is_file():
            wavfile.write(src, C.SR, r16)
        enc = tmp / f"mp3_{kbps}.mp3"
        ffmpeg("-i", src, "-c:a", "libmp3lame", "-b:a", f"{kbps}k", enc)
        dec = tmp / f"mp3_{kbps}.dec.wav"
        ffmpeg("-i", enc, "-c:a", "pcm_f32le", dec)
    else:
        src = tmp / "ref48.wav"
        if not src.is_file():
            wavfile.write(src, C.SR_CLAP, resample(ref, C.SR, C.SR_CLAP).astype(np.float32))
        enc = tmp / f"opus_{kbps}.opus"
        ffmpeg("-i", src, "-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "off", "-application", "audio", enc)
        dec = tmp / f"opus_{kbps}.dec.wav"
        ffmpeg("-c:a", "libopus", "-i", enc, "-c:a", "pcm_f32le", dec)
    sr, y = read_float(dec)
    return fit(resample(y, sr, C.SR)), enc, len(y)


def flac(r16, rate, out, tmp):
    src = Path(tmp) / f"flac_src_{rate}.wav"
    wavfile.write(src, rate, r16)
    ffmpeg("-i", src, "-c:a", "flac", "-compression_level", "5", out)


# ---------- features and measures ----------

def mel_filterbank():
    """Slaney-style mel filterbank with area normalisation (as librosa.filters.mel defaults)."""
    def hz2mel(f):
        f = np.asarray(f, dtype=np.float64)
        m = f / (200.0 / 3)
        log = f >= 1000.0
        return np.where(log, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0), m)

    def mel2hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = m * (200.0 / 3)
        log = m >= 15.0
        return np.where(log, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    fft_f = np.linspace(0, C.SR / 2, 1 + C.N_FFT // 2)
    mel_f = mel2hz(np.linspace(hz2mel(C.FMIN), hz2mel(C.FMAX), C.N_MELS + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    w *= (2.0 / (mel_f[2:] - mel_f[:-2]))[:, None]
    assert (w.max(1) > 0).all(), "empty mel filter"
    return w.astype(np.float32)


def logmel(x):
    """float32 [N_MELS, FRAMES]: natural log of mel power with a small floor."""
    import torch
    global _MEL
    if _MEL is None:
        torch.set_num_threads(1)
        _MEL = (torch.from_numpy(mel_filterbank()), torch.hann_window(C.N_FFT))
    fb, win = _MEL
    s = torch.stft(torch.from_numpy(np.asarray(x, dtype=np.float32)), C.N_FFT, C.HOP, window=win, center=True,
                   pad_mode="reflect", return_complex=True).abs() ** 2
    return torch.log(fb @ s + C.LOG_FLOOR).numpy()


def psd(x):
    """Welch power spectrum (Hann, 4,096-sample segments), as in the pre-check. A windowed estimate is
    needed: an unwindowed whole-clip FFT spreads the clip-edge jump over all frequencies."""
    return welch(x, C.SR, nperseg=4096)


def spectrum_shares(ref, spec=None):
    f, p = spec if spec is not None else psd(ref)
    band = f >= 20
    tot = p[band].sum()
    return {k: (p[band & (f >= hz)].sum() / tot if tot > 0 else np.nan)
            for k, hz in [("hf_4k", 4000), ("hf_8k", 8000), ("hf_12k", 12000), ("hf_16k", 16000)]}


def describe(ref):
    rms = np.sqrt(np.mean(ref ** 2))
    return {"rms_dbfs": 20 * np.log10(rms + 1e-12), "peak_dbfs": 20 * np.log10(np.max(np.abs(ref)) + 1e-12),
            "clip_samples": int(np.sum(np.abs(ref) >= 0.999)), **spectrum_shares(ref)}


def ref_context(ref):
    """Spectra of the reference, computed once per clip and reused for every version."""
    from scipy import fft as sfft
    m = sfft.next_fast_len(2 * len(ref), real=True)
    f, p = psd(ref)
    return {"m": m, "R": np.conj(sfft.rfft(ref, m)), "f": f, "P": p}


def lag_and_corr(ref, v, ctx, max_lag=2048):
    """Lag of the cross-correlation peak (samples, positive = version delayed), and the normalised
    correlation at lag 0 and at the peak."""
    from scipy import fft as sfft
    c = sfft.irfft(sfft.rfft(v, ctx["m"]) * ctx["R"], ctx["m"])
    window = np.concatenate([c[-max_lag:], c[:max_lag + 1]])
    k = int(np.argmax(np.abs(window)))
    denom = np.sqrt(np.sum(ref ** 2) * np.sum(v ** 2))
    if denom <= 0:
        return k - max_lag, np.nan, np.nan
    return k - max_lag, c[0] / denom, abs(window[k]) / denom


def above_db(v, ctx, hz):
    """Energy of v above `hz`, relative to the reference's total energy (dB), from Welch spectra."""
    f, pv = psd(v)
    return 10 * np.log10((pv[f > hz].sum() + 1e-30) / (ctx["P"].sum() + 1e-30))


def measures(ref, v, lm_ref, lm_v, version, ctx):
    d = v - ref
    e_ref, e_d = np.sum(ref ** 2), np.sum(d ** 2)
    lag, corr, corr_peak = lag_and_corr(ref, v, ctx)
    out = {"lag": lag, "corr0": corr, "corr_peak": corr_peak, "peak": float(np.max(np.abs(v))),
           "over_fs": int(np.sum(np.abs(v) > 1.0)),
           "finite": bool(np.isfinite(v).all() and np.isfinite(lm_v).all()),
           "noise_dbfs": 10 * np.log10(np.mean(d ** 2) + 1e-30),
           "sdr_db": 10 * np.log10(e_ref / e_d) if e_d > 0 and e_ref > 0 else np.nan,
           "lsd_db": float(np.mean(np.sqrt(np.mean(((lm_v - lm_ref) * 10 / np.log(10)) ** 2, axis=0))))}
    cut = C.VERSIONS[version].get("rate", 0) / 2 or (C.LOWPASS_HZ if version == "lp12k" else 0)
    if cut:
        out["cutoff_hz"] = cut
        out["leak_db"] = above_db(v, ctx, cut * 1.02)
        out["energy_removed"] = ctx["P"][ctx["f"] > cut].sum() / (ctx["P"].sum() + 1e-30)
    return out


def make_versions(uid, ds, file, wanted, tmp, archive_root):
    """Yield (version, 44.1 kHz float64 array, extra measures) for every wanted version of one clip."""
    ref, r16, info = reference(ds, file)
    stem = Path(file).stem

    def keep(src, version, ext):
        dst = Path(archive_root) / ds / version / f"{stem}.{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        shutil.copyfile(src, part)
        os.replace(part, dst)
        return dst

    for version in wanted:
        extra = {"raw_len": C.N, "encoded_bytes": np.nan, "archive": ""}
        spec = C.VERSIONS[version]
        if version == "ref":
            v = ref
            out = Path(tmp) / "ref.flac"
            flac(r16, C.SR, out, tmp)
            dst = keep(out, version, "flac")
        elif "rate" in spec:
            v, low = rate_version(ref, spec["rate"])
            out = Path(tmp) / f"{version}.flac"
            flac(low, spec["rate"], out, tmp)
            dst = keep(out, version, "flac")
            extra["raw_len"] = len(low)
        elif version in ("pcm8", "pcm8_bestgain"):
            peak = np.max(np.abs(ref))
            gain = 1.0 if version == "pcm8" or peak == 0 else 1.0 / peak
            v, u8 = pcm8(ref, uid, version, gain)
            extra["gain_db"] = 20 * np.log10(gain)
            dst = None
            if version == "pcm8":
                out = Path(tmp) / "pcm8.wav"
                wavfile.write(out, C.SR, u8)
                dst = keep(out, version, "wav")
        elif "codec" in spec:
            kbps = int(version.split("_")[1])
            v, enc, raw = codec(ref, r16, spec["codec"], kbps, tmp)
            dst = keep(enc, version, spec["codec"])
            extra["raw_len"] = raw
        elif version == "lp12k":
            v = lowpass(ref)
            dst = None
        else:
            raise ValueError(version)
        if dst is not None:
            extra["encoded_bytes"] = dst.stat().st_size
            extra["archive"] = str(dst.relative_to(archive_root)).replace(os.sep, "/")
        yield version, v, extra, (ref, info)
