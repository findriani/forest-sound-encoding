"""Stage 1: make every audio version once, in chunks of 25 clips, then pack the features.

A chunk is done when its measures CSV exists (written last). Rerunning skips done chunks."""
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import audio
from . import config as C
from . import manifest
from .common import log_run, now, register, save_npy, save_npz, write_csv, write_json, write_text

SCRIPT = __file__


def chunk_done(chunk):
    return (C.CHUNKS / f"{chunk}.measures.csv").is_file()


def process_chunk(chunk, rows):
    set_ = rows[0]["set"]
    wanted, clap_v = C.VERSION_SETS[set_], C.CLAP_VERSIONS[set_]
    lm = {v: [] for v in wanted}
    w48 = {v: [] for v in clap_v}
    meas, desc = [], []
    C.TMP.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with tempfile.TemporaryDirectory(dir=C.TMP) as tmp:
            lm_ref = ctx = None
            for version, v, extra, (ref, info) in audio.make_versions(r["uid"], r["dataset"], r["file"], wanted, tmp,
                                                                       C.AUDIO):
                feat = audio.logmel(v)
                if version == "ref":
                    lm_ref, ctx = feat, audio.ref_context(ref)
                    desc.append({"uid": r["uid"], **info, **audio.describe(ref)})
                lm[version].append(feat.astype(np.float16))
                if version in clap_v:
                    w48[version].append(audio.fit(audio.resample(v, C.SR, C.SR_CLAP), C.N_CLAP).astype(np.float32))
                kbps = C.VERSIONS[version]["kbps"]
                meas.append({"uid": r["uid"], "version": version,
                             "nominal_bytes": kbps * 1000 / 8 * C.CLIP_S if kbps else np.nan,
                             **extra, **audio.measures(ref, v, lm_ref, feat, version, ctx)})
    uids = np.array([r["uid"] for r in rows], dtype=str)
    save_npz(C.CHUNKS / f"{chunk}.logmel.npz", uids=uids, **{v: np.stack(a) for v, a in lm.items()})
    if clap_v:
        save_npz(C.CHUNKS / f"{chunk}.wav48.npz", uids=uids, **{v: np.stack(a) for v, a in w48.items()})
    write_csv(C.CHUNKS / f"{chunk}.descriptors.csv", pd.DataFrame(desc))
    write_csv(C.CHUNKS / f"{chunk}.measures.csv", pd.DataFrame(meas))
    return chunk


def plan(only=None):
    m = manifest.load()
    m = m[m.set != "excluded"]
    chunks = [(c, g.to_dict("records")) for c, g in m.groupby("chunk", sort=True)]
    if only:
        chunks = [x for x in chunks if x[0] in set(only)]
    return chunks


def one_thread():
    """Pool initialiser: one maths thread per worker process, since the pool already uses every CPU
    (otherwise each process may start as many BLAS threads as the host has cores)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def run(workers, only=None):
    started = now()
    import shutil
    shutil.rmtree(C.TMP, ignore_errors=True)
    for t in C.CHUNKS.glob(".*.tmp"):
        t.unlink()
    todo = [(c, rows) for c, rows in plan(only) if not chunk_done(c)]
    total = len(plan(only))
    print(f"{total - len(todo)} of {total} chunks already done; {len(todo)} to do with {workers} workers", flush=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    failed, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=one_thread) as ex:
        futs = {ex.submit(process_chunk, c, rows): c for c, rows in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                f.result()
                print(f"[{now()}] done {c} ({i}/{len(todo)}, {time.time() - t0:.0f} s)", flush=True)
            except Exception:
                failed.append(c)
                err = traceback.format_exc()
                try:
                    with open(C.LOGS / "preprocess_errors.log", "a", encoding="utf-8") as log:
                        log.write(f"--- {now()} {c}\n{err}\n")
                except OSError:   # e.g. the volume is full: report here instead of failing silently
                    print(err, flush=True)
                print(f"[{now()}] FAILED {c}: {err.strip().splitlines()[-1]} (see logs/preprocess_errors.log)",
                      flush=True)
    log_run("stage1", "preprocess", started, "failed" if failed else "ok",
            f"{len(todo) - len(failed)} chunks in {time.time() - t0:.0f} s with {workers} workers"
            + (f"; failed: {','.join(failed)}" if failed else ""))
    if failed:
        raise SystemExit(f"{len(failed)} chunks failed; rerun the same command to retry them")


def rows_for(m, ds, version):
    sets = [s for s, vs in C.VERSION_SETS.items() if version in vs]
    return m[(m.dataset == ds) & m.set.isin(sets)]


def pack(partial=False, accept_qc=""):
    """Join chunk outputs: log-mel arrays per dataset and version (manifest order), and the
    per-clip CSV tables in results/02_audio, then run the quality checks.

    A failed quality check stops here with exit status 2 and no completion marker (feat/packed.json),
    so Stage 1 does not go on to CLAP. After a person has looked at the failure, `pack --accept-qc
    "reason"` writes the marker and records the reason in the run log and the marker."""
    started = now()
    m = manifest.load()
    m = m[m.set != "excluded"]
    done = {c for c in m.chunk.unique() if chunk_done(c)}
    missing = sorted(set(m.chunk) - done)
    if missing and not partial:
        raise SystemExit(f"{len(missing)} chunks not done yet, e.g. {missing[:3]}")
    m = m[m.chunk.isin(done)]
    cache = {}

    def chunk_arrays(c):
        if c not in cache:
            cache.clear()
            cache[c] = np.load(C.CHUNKS / f"{c}.logmel.npz")
        return cache[c]

    for ds in ["fsc22", "esc50"]:
        for version in C.VERSIONS:
            rows = rows_for(m, ds, version)
            if rows.empty:
                continue
            out = np.empty((len(rows), C.N_MELS, C.FRAMES), dtype=np.float16)
            for c, g in rows.groupby("chunk", sort=False):
                z = chunk_arrays(c)
                pos = {u: i for i, u in enumerate(z["uids"])}
                out[[rows.index.get_loc(i) for i in g.index]] = z[version][[pos[u] for u in g.uid]]
            if not np.isfinite(out).all():
                raise SystemExit(f"non-finite values in {ds} {version}")
            save_npy(C.FEAT / f"logmel_{ds}_{version}.npy", out)
            write_text(C.FEAT / f"logmel_{ds}_{version}.uids.txt", "\n".join(rows.uid) + "\n")
            print(f"packed {ds} {version}: {out.shape}", flush=True)

    meas = pd.concat([pd.read_csv(C.CHUNKS / f"{c}.measures.csv") for c in sorted(done)], ignore_index=True)
    desc = pd.concat([pd.read_csv(C.CHUNKS / f"{c}.descriptors.csv") for c in sorted(done)], ignore_index=True)
    order = {u: i for i, u in enumerate(m.uid)}
    vorder = {v: i for i, v in enumerate(C.VERSIONS)}
    meas = meas.sort_values(["uid", "version"], key=lambda s: s.map(order if s.name == "uid" else vorder))
    desc = desc.sort_values("uid", key=lambda s: s.map(order))
    out_dir = C.RESULTS / "02_audio"
    write_csv(out_dir / "descriptors.csv", desc)
    write_csv(out_dir / "qc_per_clip.csv", meas[["uid", "version", "raw_len", "lag", "corr0", "corr_peak", "peak",
                                                  "over_fs", "finite", "cutoff_hz", "leak_db", "noise_dbfs"]])
    write_csv(out_dir / "degradation_per_clip.csv", meas[["uid", "version", "sdr_db", "lsd_db", "noise_dbfs",
                                                          "energy_removed"]])
    write_csv(out_dir / "storage_per_clip.csv", meas[["uid", "version", "nominal_bytes", "encoded_bytes",
                                                      "archive", "gain_db"]])
    storage(meas, m)
    reg = [("descriptors.csv", "Per-clip properties of the final reference audio: level, peak, clipping, "
                               "energy share above 4/8/12/16 kHz, downmix rule and loss"),
           ("qc_per_clip.csv", "Quality checks per clip and version: decoded length, alignment lag, correlation, "
                               "peak, samples above full scale, energy above the cutoff, difference level"),
           ("degradation_per_clip.csv", "Per clip and version: signal-to-distortion ratio, log-spectral distance "
                                        "(mel, dB), difference level, energy removed above the cutoff"),
           ("storage_per_clip.csv", "Per clip and version: nominal payload bytes, encoded file bytes, archive path, "
                                    "gain used for best-case 8-bit")]
    for f, d in reg:
        register(f"02_audio/{f}", d, SCRIPT, "stage1")
    passed = qc(meas, desc, m)
    note = f"{len(done)} chunks" + (" (partial)" if missing else "")
    if not passed and not accept_qc:
        (C.FEAT / "packed.json").unlink(missing_ok=True)
        log_run("stage1", "pack", started, "failed", note + "; quality checks failed")
        print("Quality checks FAILED: see results/02_audio/qc_report.txt. After investigating, rerun "
              "`pack --accept-qc \"reason\"` to continue anyway.", flush=True)
        raise SystemExit(2)
    if not missing:
        write_json(C.FEAT / "packed.json", {"time": now(), "chunks": len(done), "qc": "PASS" if passed else
                                            f"FAIL, accepted: {accept_qc}"})
    log_run("stage1", "pack", started, "ok", note + ("" if passed else f"; QC failed, accepted: {accept_qc}"))


def storage(meas, m):
    main = meas[meas.uid.isin(m.uid[m.set == "main"])]
    rows = []
    for version, spec in C.VERSIONS.items():
        if spec["kbps"] is None:
            continue
        g = main[main.version == version]
        mb_h = spec["kbps"] * 3600 / 8 / 1000
        enc = g.encoded_bytes.mean() if len(g) else np.nan
        rows.append({"version": version, "label": spec["label"], "type": spec["type"], "nominal_kbps": spec["kbps"],
                     "nominal_mb_per_hour": mb_h, "nominal_gb_per_day": mb_h * 24 / 1000,
                     "nominal_days_32gb": 32000 / (mb_h * 24), "clips": len(g),
                     "encoded_file_mean_bytes": enc,
                     "encoded_mb_per_hour": enc / C.CLIP_S * 3600 / 1e6 if len(g) else np.nan,
                     "encoded_format": {"ref": "FLAC", "sr32k": "FLAC", "sr16k": "FLAC", "sr8k": "FLAC",
                                        "pcm8": "WAV 8-bit"}.get(version, spec.get("codec", "").upper())})
    df = pd.DataFrame(rows)
    df["encoded_days_32gb"] = 32000 / (df.encoded_mb_per_hour * 24)
    write_csv(C.RESULTS / "02_audio" / "storage.csv", df)
    register("02_audio/storage.csv", "Storage per setting (FSC22 main set): nominal payload per hour, day and "
             "32 GB card; measured encoded size (FLAC for PCM settings, the MP3/Opus files themselves)", SCRIPT,
             "stage1", "protocol 5.3; RESTI Table 2 (planned)")


def qc(meas, desc, m):
    lines = [f"Quality-check report, {now()}", f"clips: {meas.uid.nunique()}, clip-versions: {len(meas)}", ""]
    ok = True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        lines.append(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    check("finite values", meas.finite.all(), f"{int((~meas.finite.astype(bool)).sum())} clip-versions not finite")
    shifted = meas[(meas.lag.abs() > 2) & (meas.corr_peak - meas.corr0 >= 0.02)]
    check("alignment: lag within 2 samples (45 us), or lag-0 correlation within 0.02 of the peak (periodic sounds)",
          shifted.empty, f"{len(shifted)} clip-versions shifted" +
          (f", by version {shifted.version.value_counts().to_dict()}" if len(shifted) else ""))
    small = meas[(meas.lag != 0) & (meas.lag.abs() <= 2)]
    if len(small):
        lines.append(f"[INFO] lag of 1-2 samples (not corrected; far below the 10 ms frame step): "
                     f"{small.groupby('version').lag.agg(lambda s: s.value_counts().to_dict()).to_dict()}")
    periodic = meas[(meas.lag.abs() > 2) & (meas.corr_peak - meas.corr0 < 0.02)]
    kind = np.select([meas.lag == 0, meas.lag.abs() <= 2, meas.corr_peak - meas.corr0 < 0.02],
                     ["aligned", "1-2 samples", "other lag, periodic sound"], "shifted")
    lags = (meas.assign(kind=kind).groupby(["version", "kind", "lag"]).size().reset_index(name="clip_versions"))
    write_csv(C.RESULTS / "02_audio" / "qc_lag_distribution.csv", lags)
    register("02_audio/qc_lag_distribution.csv", "Alignment lag of every version against the reference: number of "
             "clip-versions per version and lag, classed as aligned, 1-2 samples, periodic sound or shifted",
             SCRIPT, "stage1")
    if len(shifted):
        write_csv(C.RESULTS / "02_audio" / "qc_shifted_clips.csv", shifted)
        register("02_audio/qc_shifted_clips.csv", "Clip-versions failing the alignment check, for investigation",
                 SCRIPT, "stage1")
    if len(periodic):
        lines.append(f"[INFO] {len(periodic)} clip-versions peak at another lag with almost the same correlation "
                     f"(periodic sounds), by version {periodic.version.value_counts().to_dict()}")
    mp3 = meas[meas.version.str.startswith("mp3")]
    opus = meas[meas.version.str.startswith("opus")]
    check("MP3 decoded length 220,500 samples", (mp3.raw_len == C.N).all(),
          f"lengths {mp3.raw_len.value_counts().to_dict()}")
    check("Opus decoded length 240,000 samples at 48 kHz", (opus.raw_len == C.N_CLAP).all(),
          f"lengths {opus.raw_len.value_counts().to_dict()}")
    cut = meas[meas.cutoff_hz.notna()]
    for v, g in cut.groupby("version"):
        check(f"{v}: energy above cutoff below -60 dB", (g.leak_db < -60).all(),
              f"max {g.leak_db.max():.1f} dB, median {g.leak_db.median():.1f} dB")
    p8 = meas[meas.version == "pcm8"]
    if len(p8):
        med = p8.noise_dbfs.median()
        check("8-bit noise near -48.2 dBFS", abs(med + 48.2) < 0.5,
              f"median {med:.2f} dBFS, 5-95% {p8.noise_dbfs.quantile(.05):.2f} to {p8.noise_dbfs.quantile(.95):.2f}")
    for v in [v for v in C.VERSIONS if v.startswith(("mp3", "opus"))]:
        g = meas[meas.version == v]
        if len(g):
            lines.append(f"[INFO] {v}: {int((g.over_fs > 0).sum())} clips exceed full scale after decoding "
                         f"(kept, not clipped); median SDR {g.sdr_db.median():.1f} dB")
    rules = desc.downmix.str.replace(r" \(\d\)", "", regex=True).value_counts().to_dict()
    lines.append(f"[INFO] downmix rules: {rules}")
    pre = pd.to_numeric(m.set_index("uid").precheck_downmix_db, errors="coerce").reindex(desc.uid)
    louder = desc.set_index("uid").downmix.str.startswith("louder")
    known = pre.notna()
    check("louder-channel clips match the pre-check (main and ESC-50)",
          (louder[known] == (pre[known] < C.DOWNMIX_LOUDER_DB)).all(),
          f"{int(louder.sum())} clips use the louder channel")
    lines += ["", "OVERALL: " + ("PASS" if ok else "FAIL")]
    write_text(C.RESULTS / "02_audio" / "qc_report.txt", "\n".join(lines) + "\n")
    register("02_audio/qc_report.txt", "Quality-check report for all audio versions (must pass before the GPU stage)",
             SCRIPT, "stage1")
    sheet(m)
    print("\n".join(lines))
    return ok


def sheet(m):
    """One clip in every version as log-mel images (clip with the most energy above 16 kHz)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    desc = pd.read_csv(C.RESULTS / "02_audio" / "descriptors.csv")
    main = desc[desc.uid.isin(m.uid[m.set == "main"])]
    if main.empty:
        return
    uid = main.sort_values("hf_16k").uid.iloc[-1]
    vs = C.VERSION_SETS["main"]
    fig, axes = plt.subplots(4, 4, figsize=(16, 11), sharex=True, sharey=True)
    for ax, v in zip(axes.flat, vs):
        ids = (C.FEAT / f"logmel_fsc22_{v}.uids.txt").read_text().split()
        x = np.load(C.FEAT / f"logmel_fsc22_{v}.npy", mmap_mode="r")[ids.index(uid)].astype(np.float32)
        ax.imshow(x, origin="lower", aspect="auto", vmin=-20, vmax=x.max())
        ax.set_title(C.VERSIONS[v]["label"], fontsize=9)
    for ax in axes.flat[len(vs):]:
        ax.axis("off")
    fig.suptitle(f"{uid}: log-mel (128 bands, 0-22.05 kHz) in every version", fontsize=11)
    fig.tight_layout()
    path = C.RESULTS / "02_audio" / "qc_spectrograms.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    register("02_audio/qc_spectrograms.png", f"QC sheet: {uid} in all versions (data: work/feat log-mel arrays)",
             SCRIPT, "stage1")
