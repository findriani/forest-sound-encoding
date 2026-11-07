"""Time one-off preprocessing per source clip on this machine (single process):
load from zip, mono, soxr to 44.1 kHz, 10 settings (soxr, TPDF 8-bit, ffmpeg
MP3/Opus via temp files), 48 kHz copy for CLAP, log-mel for the CNN."""
import io
import os
import subprocess
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pylib"))
import numpy as np  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
from scipy.io import wavfile  # noqa: E402

ZIP, N = sys.argv[1], int(sys.argv[2])
SR = 44100
torch.set_num_threads(1)


def mel_fb(sr=SR, n_fft=2048, n_mels=128):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(f)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return torch.from_numpy(fb)


FB, WIN = mel_fb(), torch.hann_window(2048)


def logmel(x):
    s = torch.stft(torch.from_numpy(np.asarray(x, np.float32)), 2048, 441, window=WIN, return_complex=True).abs() ** 2
    return torch.log10(FB @ s + 1e-10).half().numpy()


def load(b):
    sr, x = wavfile.read(io.BytesIO(b))
    x = x / 32768.0 if x.dtype == np.int16 else x / 2147483648.0 if x.dtype == np.int32 else x
    x = np.asarray(x, np.float64)
    return sr, (x.mean(1) if x.ndim > 1 else x)


def fit(x, n=5 * SR):
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


def codec(ref16, tmp, args, ext):
    src, enc = os.path.join(tmp, "r.wav"), os.path.join(tmp, "e." + ext)
    wavfile.write(src, SR, ref16)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, *args, enc], check=True)
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", enc, "-f", "f32le", "-ac", "1", "-"],
                         check=True, capture_output=True).stdout
    x = np.frombuffer(out, np.float32).astype(np.float64)
    dec_sr = 48000 if ext == "opus" else SR
    return (soxr.resample(x, dec_sr, SR, "VHQ") if dec_sr != SR else x), os.path.getsize(enc)


z = zipfile.ZipFile(ZIP)
names = sorted(n for n in z.namelist() if n.endswith(".wav"))
rng = np.random.default_rng(0)
pick = [names[i] for i in rng.choice(len(names), N, replace=False)]
T = dict.fromkeys(["load", "ref44k", "rates", "8bit", "mp3", "opus", "to48k", "logmel"], 0.0)
srs = []
with tempfile.TemporaryDirectory() as tmp:
    for n in pick:
        t = time.perf_counter()
        sr, x = load(z.read(n))
        srs.append(sr)
        T["load"] += time.perf_counter() - t; t = time.perf_counter()
        ref = fit(soxr.resample(x, sr, SR, "VHQ") if sr != SR else x)
        ref16 = np.clip(np.round(ref * 32767), -32768, 32767).astype(np.int16)
        ref = ref16 / 32768.0
        T["ref44k"] += time.perf_counter() - t; t = time.perf_counter()
        vers = [ref]
        for r in (32000, 16000, 8000):
            vers.append(fit(soxr.resample(soxr.resample(ref, SR, r, "VHQ"), r, SR, "VHQ")))
        T["rates"] += time.perf_counter() - t; t = time.perf_counter()
        d = rng.random(len(ref)) - rng.random(len(ref))
        vers.append((np.round(ref * 128 + d).clip(-128, 127) / 128).astype(np.float32))
        T["8bit"] += time.perf_counter() - t; t = time.perf_counter()
        for k in (128, 64, 32):
            vers.append(fit(codec(ref16, tmp, ["-c:a", "libmp3lame", "-b:a", f"{k}k"], "mp3")[0]))
        T["mp3"] += time.perf_counter() - t; t = time.perf_counter()
        for k in (128, 64, 32):
            vers.append(fit(codec(ref16, tmp, ["-c:a", "libopus", "-b:a", f"{k}k", "-vbr", "off",
                                               "-application", "audio"], "opus")[0]))
        T["opus"] += time.perf_counter() - t; t = time.perf_counter()
        v48 = [soxr.resample(v, SR, 48000, "VHQ") for v in vers]
        T["to48k"] += time.perf_counter() - t; t = time.perf_counter()
        mels = [logmel(v) for v in vers]
        T["logmel"] += time.perf_counter() - t

tot = sum(T.values())
print(f"{N} clips, native rates {sorted(set(srs))}, {len(vers)} versions each, mel shape {mels[0].shape}")
for k, v in T.items():
    print(f"{k:8s} {v / N * 1000:7.1f} ms per source clip ({v / tot * 100:4.1f}%)")
print(f"total    {tot / N:7.2f} s per source clip, single process")
