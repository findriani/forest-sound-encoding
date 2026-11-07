"""Group macro-F1, the paired recording-level bootstrap and the verdicts (protocol 5.6).

All comparisons use the same bootstrap draws (fixed seed), so they are paired across settings,
models and scenarios. Each draw resamples recordings with replacement and keeps all their clips."""
import numpy as np
import pandas as pd

from . import config as C


def f1_by_class(y, p, n, w=None):
    """Per-class F1 from integer labels; NaN for classes with no true and no predicted clips.
    w: optional clip weights [draws, clips]."""
    if w is None:
        w = np.ones((1, len(y)))
    eye = np.eye(n)
    tp = w @ (eye[y] * (y == p)[:, None])
    true, pred = w @ eye[y], w @ eye[p]
    denom = true + pred
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 2 * tp / denom, np.nan)


def group_scores(f1, classes):
    """Mean F1 per group (and over all classes) from per-class F1 [draws, classes]."""
    out = {g: np.nanmean(f1[:, [classes.index(c) for c in cs if c in classes]], axis=1)
           for g, cs in C.GROUPS.items()}
    out["all"] = np.nanmean(f1, axis=1)
    return out


def draws(recordings, n=C.BOOT["n"], seed=C.BOOT["seed"], batch=1000):
    """Yield clip-weight matrices [batch, clips]: how often each clip's recording was drawn."""
    codes, uniq = pd.factorize(pd.Series(recordings))
    r = len(uniq)
    rng = np.random.default_rng(seed)
    for s in range(0, n, batch):
        b = min(batch, n - s)
        counts = rng.multinomial(r, np.full(r, 1.0 / r), size=b)
        yield counts[:, codes].astype(np.float64)


def paired_bootstrap(y, p_ref, p_set, recordings, classes, **kw):
    """Replicates of group macro-F1 for the reference and a setting on the same draws.
    Returns a DataFrame [replicate, group, f1_ref, f1_set, delta]."""
    n = len(classes)
    parts = []
    start = 0
    for w in draws(recordings, **kw):
        a = group_scores(f1_by_class(y, p_ref, n, w), classes)
        b = group_scores(f1_by_class(y, p_set, n, w), classes)
        for g in a:
            parts.append(pd.DataFrame({"replicate": np.arange(start, start + len(w)), "group": g,
                                       "f1_ref": a[g], "f1_set": b[g]}))
        start += len(w)
    df = pd.concat(parts, ignore_index=True)
    df["delta"] = df.f1_set - df.f1_ref
    return df


def verdict(lo, hi, margin=C.BOOT["margin"]):
    if lo > -margin:
        return "Acceptable"
    if hi < -margin:
        return "Too much loss"
    return "Not established"


def summarise(y, p_ref, p_set, reps, classes):
    """Point estimates, Bonferroni bounds (0.5/99.5 percentiles), extra percentiles and the verdict per group."""
    n = len(classes)
    a = group_scores(f1_by_class(y, p_ref, n), classes)
    b = group_scores(f1_by_class(y, p_set, n), classes)
    rows = []
    for g, d in reps.groupby("group", sort=False):
        q = np.nanpercentile(d.delta, [C.BOOT["lo"], 2.5, 5, 50, 95, 97.5, C.BOOT["hi"]])
        rows.append({"group": g, "f1_ref": a[g][0], "f1_set": b[g][0], "delta": b[g][0] - a[g][0],
                     "lo_bonferroni": q[0], "hi_bonferroni": q[6], "p2_5": q[1], "p5": q[2], "p50": q[3],
                     "p95": q[4], "p97_5": q[5], "verdict": verdict(q[0], q[6]),
                     "replicates_nan": int(d.delta.isna().sum())})
    return pd.DataFrame(rows)


def selftest(out_dir):
    """Bootstrap on fake predictions over the real FSC22 main set: an unchanged setting must be
    Acceptable and a heavily degraded one Too much loss. Writes replicates and a summary."""
    import time
    from .common import write_csv, write_text
    m = pd.read_csv(C.META / "manifest.csv", keep_default_na=False)
    m = m[m.set == "main"].reset_index(drop=True)
    classes = C.CLASSES24
    y = m.cls.map({c: i for i, c in enumerate(classes)}).to_numpy()
    rng = np.random.default_rng(0)

    def noisy(acc):
        p = y.copy()
        wrong = rng.random(len(y)) > acc
        p[wrong] = rng.integers(0, len(classes), wrong.sum())
        return p

    p_ref = noisy(0.85)
    settings = {"same": p_ref.copy(), "slightly_worse": np.where(rng.random(len(y)) < 0.01, noisy(0.0), p_ref),
                "much_worse": noisy(0.55)}
    t0 = time.time()
    rows, reps_all = [], []
    for name, p in settings.items():
        reps = paired_bootstrap(y, p_ref, p, m.recording.to_numpy(), classes)
        reps_all.append(reps.assign(setting=name))
        rows.append(summarise(y, p_ref, p, reps, classes).assign(setting=name))
    secs = time.time() - t0
    summ = pd.concat(rows, ignore_index=True)
    write_csv(out_dir / "bootstrap_selftest_summary.csv", summ)
    write_csv(out_dir / "bootstrap_selftest_replicates.csv", pd.concat(reps_all, ignore_index=True))
    ok = (summ[summ.setting == "same"].verdict == "Acceptable").all() and \
         (summ[(summ.setting == "much_worse")].verdict == "Too much loss").all()
    write_text(out_dir / "bootstrap_selftest.txt",
               f"{'PASS' if ok else 'FAIL'}: {len(settings)} settings x {C.BOOT['n']} draws over "
               f"{m.recording.nunique()} recordings in {secs:.0f} s\n{summ.to_string(index=False)}\n")
    print(summ[["setting", "group", "delta", "lo_bonferroni", "hi_bonferroni", "verdict"]].to_string(index=False))
    print(f"{'PASS' if ok else 'FAIL'} in {secs:.0f} s")
    return ok
