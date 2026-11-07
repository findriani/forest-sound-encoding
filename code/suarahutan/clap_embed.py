"""CLAP audio embeddings per chunk and version, and the near-duplicate pair list.

One unit is one chunk (25 clips) in one version; its file in emb/chunks/ marks it done.
The reference version runs in Stage 1 (needed for the near-duplicate check), the rest in Stage 3."""
import os
import re
import time

import numpy as np
import pandas as pd

from . import config as C
from . import manifest
from .common import log_run, now, register, save_npy, sha256_file, write_csv, write_json, write_text

SCRIPT = __file__
CKPT = os.environ.get("SH_CLAP_CKPT", str(C.ROOT / "cache" / "630k-audioset-best.pt"))


class FakeClap:
    """Stand-in for tests without laion_clap: L2-normalised mean log-power in 512 frequency bands.
    Like laion_clap, it rounds the audio to int16 (clipping at +-1) unless use_tensor=True."""
    def get_audio_embedding_from_data(self, x, use_tensor=False):
        import torch
        x = np.asarray(x.cpu() if use_tensor else x, dtype=np.float32)
        if not use_tensor:
            x = (np.clip(x, -1, 1) * 32767).astype(np.int16) / np.float32(32767)
        frames = x.shape[1] // 1024
        spec = np.abs(np.fft.rfft(x[:, :frames * 1024].reshape(len(x), frames, 1024), axis=-1)[..., :512]) ** 2
        e = np.log(spec.mean(1) + 1e-10)
        e -= e.mean(1, keepdims=True)
        e = (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)
        return torch.from_numpy(e) if use_tensor else e


def embed(model, x):
    """CLAP embeddings of 48 kHz float32 waveforms (one clip per row), kept as float.

    With use_tensor=False, laion_clap first rounds the audio to int16 and clips it to +-1, which
    would change the codec versions (decoded MP3 and Opus can exceed full scale). A float tensor
    with use_tensor=True skips that step; the result is a tensor, detached here to NumPy."""
    import torch
    with torch.no_grad():
        e = model.get_audio_embedding_from_data(x=torch.as_tensor(np.asarray(x, dtype=np.float32)), use_tensor=True)
    return e.detach().float().cpu().numpy()


def load_model(fake, device):
    if fake:
        return FakeClap()
    import laion_clap
    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-tiny", device=device)
    model.load_ckpt(CKPT)
    model.eval()
    return model


def unit_path(chunk, version):
    return C.EMB / "chunks" / f"{chunk}__{version}.npy"


def units(versions):
    m = manifest.load()
    m = m[m.set.isin(["main", "esc"])]
    out = []
    for chunk, g in m.groupby("chunk", sort=True):
        for v in C.CLAP_VERSIONS[g.set.iloc[0]]:
            if versions is None or v in versions:
                out.append((chunk, v))
    return out


def run(versions=None, fake=False, device=None, batch=32, partial=False):
    import torch
    started = now()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    todo = [(c, v) for c, v in units(versions) if not unit_path(c, v).is_file()]
    if partial:
        todo = [(c, v) for c, v in todo if (C.CHUNKS / f"{c}.wav48.npz").is_file()]
    print(f"CLAP: {len(todo)} chunk-versions to embed on {device}", flush=True)
    if not todo:
        return
    model, t0, cached = load_model(fake, device), time.time(), {}
    for i, (chunk, v) in enumerate(todo, 1):
        if chunk not in cached:
            cached.clear()
            cached[chunk] = np.load(C.CHUNKS / f"{chunk}.wav48.npz")
        x = cached[chunk][v]
        e = np.concatenate([embed(model, x[s:s + batch]) for s in range(0, len(x), batch)])
        save_npy(unit_path(chunk, v), e.astype(np.float32))
        if i % 20 == 0 or i == len(todo):
            print(f"[{now()}] CLAP {i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    log_run("stage1" if versions == ["ref"] else "stage3", "clap" + ("_fake" if fake else ""), started, "ok",
            f"{len(todo)} chunk-versions on {device} in {time.time() - t0:.0f} s")


def _cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def _wave(uid, version, m):
    z = np.load(C.CHUNKS / f"{m.at[uid, 'chunk']}.wav48.npz")
    return z[version][list(z["uids"]).index(uid)]


def check(fake=False, device=None):
    """CLAP check on a few representative clips before embeddings are kept (Stage 1 and the pod dry run).

    Uses the 48 kHz chunks already made: one reference clip per class present, plus the decoded MP3 or
    Opus clip that exceeds full scale the most. Hard checks: embeddings are finite, 512-dimensional and
    of unit length; the same input gives the same embedding twice, and alone or in a batch; the float
    path keeps audio above full scale (a clip scaled so that 10% of its samples exceed +-1 gives a
    different embedding from its clipped copy). Logged only: how far the package's int16 path would
    move each clip, and zero-shot accuracy on the reference clips (real model only)."""
    import importlib.metadata as md
    import torch
    started = now()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = manifest.load().set_index("uid", drop=False)
    have = sorted(p.name[:-len(".wav48.npz")] for p in C.CHUNKS.glob("*.wav48.npz"))
    if not have:
        raise SystemExit("no 48 kHz chunks yet: run preprocess first")
    picks = m[m.chunk.isin(have) & (m.set == "main")].groupby("cls", sort=True).head(1)
    x = np.stack([_wave(u, "ref", m) for u in picks.uid])
    meas = pd.concat([pd.read_csv(C.CHUNKS / f"{c}.measures.csv") for c in have], ignore_index=True)
    codec = meas[meas.version.str.startswith(("mp3", "opus")) & meas.uid.isin(m.uid[m.set == "main"])]
    loud = codec.sort_values("peak").iloc[-1]
    x_loud = _wave(loud.uid, loud.version, m)

    model = load_model(fake, device)
    lines = [f"CLAP check, {now()}, device {device}" + (" (stand-in model, test only)" if fake else "")]
    if not fake:
        size = os.path.getsize(CKPT)
        lines.append(f"laion_clap {md.version('laion_clap')}, transformers {md.version('transformers')}, "
                     f"torch {torch.__version__}; checkpoint {CKPT} ({size / 1e6:.0f} MB, sha256 {sha256_file(CKPT)})")
    ok = True

    def hard(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        lines.append(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    e1, e2 = embed(model, x), embed(model, x)
    norms = np.linalg.norm(e1, axis=1)
    hard("shape, finite, unit length", e1.shape == (len(x), 512) and np.isfinite(e1).all()
         and np.abs(norms - 1).max() < 1e-3, f"shape {e1.shape}, norms {norms.min():.6f} to {norms.max():.6f}")
    hard("same input twice gives the same embedding", _cos(e1, e2).min() > 0.99999,
         f"lowest cosine {_cos(e1, e2).min():.8f}")
    single = np.concatenate([embed(model, x[i:i + 1]) for i in range(len(x))])
    hard("alone or in a batch gives the same embedding", _cos(e1, single).min() > 0.9999,
         f"lowest cosine {_cos(e1, single).min():.8f}")
    s = 1 / max(np.quantile(np.abs(x[0]), 0.9), 1e-6)
    over = x[0] * s
    e_float, e_clip = embed(model, over[None]), embed(model, np.clip(over, -1, 1)[None])
    e_int16 = np.asarray(model.get_audio_embedding_from_data(x=over[None].astype(np.float32), use_tensor=False))
    gap = 1 - _cos(e_float, e_clip)[0]
    hard("float path keeps audio above full scale", gap > 1e-4,
         f"{picks.uid.iloc[0]} scaled so 10% of samples exceed +-1: 1 - cosine(float, clipped copy) = {gap:.2e}")
    lines.append(f"[INFO] package's int16 path on the same input: cosine to the clipped copy "
                 f"{_cos(e_int16, e_clip)[0]:.6f}, to the float path {_cos(e_int16, e_float)[0]:.6f}")

    rows = []
    for name, wave, version in [(u, w, "ref") for u, w in zip(picks.uid, x)] + [(loud.uid, x_loud, loud.version)]:
        a = embed(model, wave[None])
        b = np.asarray(model.get_audio_embedding_from_data(x=wave[None].astype(np.float32), use_tensor=False))
        rows.append({"uid": name, "cls": m.at[name, "cls"], "version": version, "peak": float(np.abs(wave).max()),
                     "samples_over_full_scale": int((np.abs(wave) > 1).sum()), "norm": float(np.linalg.norm(a)),
                     "cosine_float_vs_int16_path": float(_cos(a, b)[0])})
    clips = pd.DataFrame(rows)
    r = clips.iloc[-1]
    lines.append(f"[INFO] loudest decoded clip {r.uid} {r.version}: peak {r.peak:.3f}, {r.samples_over_full_scale} "
                 f"samples over full scale; the int16 path would move its embedding to cosine "
                 f"{r.cosine_float_vs_int16_path:.6f}")
    lines.append(f"[INFO] reference clips within full scale: float vs int16 path cosine "
                 f"{clips.cosine_float_vs_int16_path.iloc[:-1].min():.6f} at the lowest")
    if not fake:
        try:
            names = [re.sub(r"(?<!^)(?=[A-Z])", " ", c).lower().replace("flaping", "flapping") for c in C.CLASSES24]
            t = np.asarray(model.get_text_embedding([f"This is a sound of {n}." for n in names], use_tensor=False))
            guess = np.array(C.CLASSES24)[(e1 @ t.T).argmax(1)]
            clips.loc[:len(x) - 1, "zero_shot"] = guess
            lines.append(f"[INFO] zero-shot sanity check: {int((guess == picks.cls.to_numpy()).sum())} of {len(x)} "
                         f"reference clips named correctly among 24 classes (chance: {len(x) / 24:.1f})")
        except Exception as ex:
            lines.append(f"[INFO] zero-shot check not run: {type(ex).__name__}: {ex}")
    lines += ["", "OVERALL: " + ("PASS" if ok else "FAIL")]
    tag = "_fake" if fake else ""
    write_text(C.META / f"clap_check{tag}.txt", "\n".join(lines) + "\n")
    write_csv(C.META / f"clap_check{tag}_clips.csv", clips)
    register(f"01_meta/clap_check{tag}.txt", "CLAP check on representative clips: versions, checkpoint hash, "
             "unit length, repeatability, batch invariance, float path above full scale, zero-shot sanity",
             SCRIPT, "stage1")
    register(f"01_meta/clap_check{tag}_clips.csv", "CLAP check per clip: peak, samples over full scale, cosine "
             "between the float path and the package's int16 path", SCRIPT, "stage1")
    log_run("stage1", "clap_check" + tag, started, "ok" if ok else "failed", f"{len(x)} reference clips")
    print("\n".join(lines), flush=True)
    if not ok:
        raise SystemExit("CLAP check failed: see results/01_meta/clap_check.txt")


def pack(versions=None, partial=False):
    """emb/clap_<dataset>_<version>.npy in manifest order, with a .uids.txt file beside it."""
    m = manifest.load()
    for ds, sets in [("fsc22", ["main"]), ("esc50", ["esc"])]:
        rows = m[(m.dataset == ds) & m.set.isin(sets)]
        for v in C.CLAP_VERSIONS[sets[0]]:
            if versions is not None and v not in versions:
                continue
            parts, uids = [], []
            for chunk, g in rows.groupby("chunk", sort=True):
                p = unit_path(chunk, v)
                if not p.is_file():
                    if partial:
                        continue
                    raise SystemExit(f"missing CLAP unit {chunk} {v}")
                ids = list(np.load(C.CHUNKS / f"{chunk}.wav48.npz")["uids"])
                e = np.load(p)
                parts.append(e[[ids.index(u) for u in g.uid]])
                uids += list(g.uid)
            if parts:
                save_npy(C.EMB / f"clap_{ds}_{v}.npy", np.concatenate(parts))
                write_text(C.EMB / f"clap_{ds}_{v}.uids.txt", "\n".join(uids) + "\n")
                print(f"packed CLAP {ds} {v}: {len(uids)}", flush=True)
    if versions is None and not partial:
        write_json(C.EMB / "packed_all.json", {"time": now()})


def clean():
    """Delete chunk files that are fully packed: log-mel chunks after `pack`, 48 kHz chunks after all CLAP
    embeddings are packed."""
    freed = 0
    for marker, pattern in [(C.FEAT / "packed.json", "*.logmel.npz"), (C.EMB / "packed_all.json", "*.wav48.npz")]:
        if not marker.is_file():
            print(f"kept {pattern}: {marker.name} not found")
            continue
        for p in C.CHUNKS.glob(pattern):
            freed += p.stat().st_size
            p.unlink()
    print(f"freed {freed / 1e9:.1f} GB")


def name_pairs(m):
    """FSC22 clips without a Freesound ID, in different recording groups, whose file names share a number
    of 6 or more digits (for example tree-felli_07058029 and felli_07058029). They are listened to
    whatever their CLAP similarity."""
    d = m[(m.dataset == "fsc22") & (m.set != "excluded") & m.recording.str.startswith("src:")]
    by_num = {}
    for uid, src, rec in zip(d.index, d.source, d.recording):
        for num in set(re.findall(r"\d{6,}", src)):
            by_num.setdefault(num, []).append((uid, rec))
    pairs = set()
    for items in by_num.values():
        for i, (a, ra) in enumerate(items):
            for b, rb in items[i + 1:]:
                if ra != rb:
                    pairs.add(tuple(sorted((a, b))))
    return sorted(pairs)


def near_duplicates(top=100, threshold=0.98):
    """Most similar pairs of reference clips from different recordings (FSC22-FSC22 and ESC-50-FSC22),
    plus the pairs whose file names suggest one recording (name_pairs), whatever their similarity."""
    m = manifest.load().set_index("uid")
    e, uids = [], []
    for ds in ["fsc22", "esc50"]:
        e.append(np.load(C.EMB / f"clap_{ds}_ref.npy"))
        uids += (C.EMB / f"clap_{ds}_ref.uids.txt").read_text().split()
    e = np.concatenate(e).astype(np.float64)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    sim = e @ e.T
    rec = m.loc[uids, "recording"].to_numpy()
    ds = np.array([u.split(":")[0] for u in uids])
    i, j = np.triu_indices(len(uids), 1)
    keep = (rec[i] != rec[j]) & ~((ds[i] == "esc50") & (ds[j] == "esc50"))
    i, j, s = i[keep], j[keep], sim[i[keep], j[keep]]
    order = np.argsort(-s)
    pick = order[(np.arange(len(order)) < top) | (s[order] >= threshold)]
    pos = {u: n for n, u in enumerate(uids)}
    found = [(uids[i[k]], uids[j[k]], s[k], "CLAP similarity") for k in pick]
    seen = {tuple(sorted(p[:2])) for p in found}
    for a, b in name_pairs(m):
        if (a, b) not in seen:
            cos = sim[pos[a], pos[b]] if a in pos and b in pos else np.nan
            found.append((a, b, cos, "file names suggest one recording"))
    rows = []
    for rank, (a, b, cos, reason) in enumerate(found, 1):
        rows.append({"rank": rank, "cosine": cos, "uid_a": a, "uid_b": b, "file_a": m.at[a, "file"],
                     "file_b": m.at[b, "file"], "cls_a": m.at[a, "cls"], "cls_b": m.at[b, "cls"],
                     "recording_a": m.at[a, "recording"], "recording_b": m.at[b, "recording"],
                     "source_a": m.at[a, "source"], "source_b": m.at[b, "source"],
                     "pair_type": f"{m.at[a, 'dataset']}-{m.at[b, 'dataset']}", "reason": reason,
                     "decision": "", "note": ""})
    df = pd.DataFrame(rows)
    write_csv(C.META / "near_dup_pairs.csv", df)
    register("01_meta/near_dup_pairs.csv", f"Near-duplicate candidates: top {top} CLAP cosine pairs of reference clips "
             f"from different recordings, all pairs >= {threshold}, and pairs whose file names suggest one recording; "
             "decision column filled after listening", SCRIPT, "stage1", "protocol 5.1")
    print(df.head(10).to_string(index=False))
    return df
