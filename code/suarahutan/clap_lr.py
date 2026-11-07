"""Stage 4: logistic regression on CLAP embeddings (both scenarios, ESC-50 final models) and the
recording-leakage audit. Runs on CPU; each unit is saved as it finishes, so a rerun skips it.

Regularisation strength C is chosen by five-fold cross-validation inside the training folds,
grouped by recording (protocol 5.4); the leakage audit's random splits use random inner folds."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import folds as F
from .collect import scenario
from .common import register, write_csv

SCRIPT = __file__
# 1e-5 and 1e-4 added after the first run chose 0.001, the lowest value, in 30 of 55 units (RESULTS_NOTES 4.3)
GRID = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
UNITS = C.ROOT / "clap_lr"


def embeddings(ds, version):
    ids = (C.EMB / f"clap_{ds}_{version}.uids.txt").read_text().split()
    return pd.DataFrame(np.load(C.EMB / f"clap_{ds}_{version}.npy"), index=ids)


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))


def proba(lr, x):
    """Probabilities in all 24 class columns (classes absent from training get 0)."""
    out = np.zeros((len(x), len(C.CLASSES24)))
    out[:, lr.classes_] = lr.predict_proba(x)
    return out


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=np.unique(y))


def tune(x, y, groups, splitter):
    scores = {c: [] for c in GRID}
    for tr, va in splitter.split(x, y, groups):
        for c in GRID:
            scores[c].append(macro_f1(y[va], model(c).fit(x[tr], y[tr]).predict(x[va])))
    mean = {c: float(np.mean(s)) for c, s in scores.items()}
    best = max(GRID, key=lambda c: (mean[c], -c))
    return best, mean


def cv_unit(train_version, k, f, cmap):
    """One outer fold: tune C on the training folds, fit, predict the test fold under every version."""
    out = UNITS / f"cv_{train_version}_f{k}.csv"
    if out.is_file():
        return
    m = f[f.set == "main"]
    tr, te = m[m.fold_main != k], m[m.fold_main == k]
    xe = embeddings("fsc22", train_version)
    x, y = xe.loc[tr.uid].to_numpy(), tr.cls.map(cmap).to_numpy()
    best, mean = tune(x, y, tr.rec_group.to_numpy(),
                      StratifiedGroupKFold(C.FOLDS, shuffle=True, random_state=C.SEED + 1 + k))
    lr = model(best).fit(x, y)
    rows = []
    for v in C.CLAP_VERSIONS["main"]:
        p = proba(lr, embeddings("fsc22", v).loc[te.uid].to_numpy())
        rows.append(frame(te, p, "clap", "", k, train_version, v))
    df = pd.concat(rows, ignore_index=True)
    df["chosen_C"] = best
    df["inner_scores"] = ";".join(f"{c}:{s:.4f}" for c, s in mean.items())
    UNITS.mkdir(parents=True, exist_ok=True)
    write_csv(out, df)


def final_unit(train_version, f, cmap, c):
    out = UNITS / f"final_{train_version}.csv"
    if out.is_file():
        return
    m = f[f.set == "main"]
    esc = f[f.esc_use]
    lr = model(c).fit(embeddings("fsc22", train_version).loc[m.uid].to_numpy(), m.cls.map(cmap).to_numpy())
    rows = [frame(esc, proba(lr, embeddings("esc50", v).loc[esc.uid].to_numpy()), "clap", "", "final",
                  train_version, v) for v in C.CLAP_VERSIONS["esc"]]
    df = pd.concat(rows, ignore_index=True)
    df["chosen_C"] = c
    UNITS.mkdir(parents=True, exist_ok=True)
    write_csv(out, df)


def leakage_unit(kind, seed, f, cmap, splits):
    out = UNITS / f"leak_{kind}_s{seed}.csv"
    if out.is_file():
        return
    m = f[f.set == "main"].set_index("uid")
    s = splits[(splits.split_type == kind) & (splits.seed == seed)]
    xe = embeddings("fsc22", "ref")
    rows = []
    for k in range(C.FOLDS):
        te_ids = s.uid[s.fold == k]
        tr_ids = s.uid[s.fold != k]
        x, y = xe.loc[tr_ids].to_numpy(), m.loc[tr_ids, "cls"].map(cmap).to_numpy()
        inner = (StratifiedGroupKFold(C.FOLDS, shuffle=True, random_state=seed) if kind == "grouped"
                 else StratifiedKFold(C.FOLDS, shuffle=True, random_state=seed))
        best, _ = tune(x, y, m.loc[tr_ids, "rec_group"].to_numpy(), inner)
        p = model(best).fit(x, y).predict(xe.loc[te_ids].to_numpy())
        yt = m.loc[te_ids, "cls"].map(cmap).to_numpy()
        rows.append({"split_type": kind, "seed": seed, "fold": k, "chosen_C": best, "n_test": len(te_ids),
                     "macro_f1": macro_f1(yt, p), "accuracy": accuracy_score(yt, p),
                     "pred": ";".join(map(str, p)), "uids": ";".join(te_ids)})
    UNITS.mkdir(parents=True, exist_ok=True)
    write_csv(out, pd.DataFrame(rows))


def frame(rows, p, model_name, seed, fold, train_version, test_version):
    classes = C.CLASSES24
    df = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])  # full precision (see collect.py)
    df.insert(0, "uid", rows.uid.to_numpy())
    df.insert(1, "cls", rows.cls.to_numpy())
    df.insert(2, "pred", np.array(classes)[p.argmax(1)])
    df.insert(3, "correct", df.cls == df.pred)
    for i, (k, v) in enumerate([("job_id", f"clap_{train_version}_f{fold}"), ("model", model_name), ("seed", seed),
                                ("fold", fold), ("train_version", train_version), ("test_version", test_version),
                                ("scenario", scenario(train_version, test_version))]):
        df.insert(i, k, v)
    return df


def run(n_jobs=None, leakage=True, partial=False):
    n_jobs = n_jobs or C.CPUS
    f = F.load()
    have = set(embeddings("fsc22", "ref").index) | set(embeddings("esc50", "ref").index)
    missing = int((f.set == "main").sum() - f[f.set == "main"].uid.isin(have).sum())
    missing += int(f.esc_use.sum() - f[f.esc_use].uid.isin(have).sum())
    if missing and not partial:
        raise SystemExit(f"{missing} main or ESC-50 clips have no CLAP embedding (use --partial only for tests)")
    if missing:
        print(f"WARNING: {missing} clips have no CLAP embedding; using the clips that have one (test only)")
    f = f[f.uid.isin(have)]
    cmap = {c: i for i, c in enumerate(C.CLASSES24)}
    versions = ["ref"] + C.SETTINGS
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(cv_unit)(v, k, f, cmap) for v in versions for k in range(C.FOLDS))
    cv = pd.concat([pd.read_csv(UNITS / f"cv_{v}_f{k}.csv") for v in versions for k in range(C.FOLDS)],
                   ignore_index=True)
    chosen = cv.groupby(["train_version", "fold"]).chosen_C.first()
    tuning = []
    for (v, k), g in cv.groupby(["train_version", "fold"]):
        for item in g.inner_scores.iloc[0].split(";"):
            c, s = item.split(":")
            tuning.append({"train_version": v, "fold": k, "C": float(c), "inner_macro_f1": float(s),
                           "chosen": float(c) == g.chosen_C.iloc[0]})
    write_csv(C.RESULTS / "04_training" / "clap_lr_tuning.csv", pd.DataFrame(tuning))
    finals = {v: float(np.median(chosen[v])) for v in versions}
    Parallel(n_jobs=n_jobs)(delayed(final_unit)(v, f, cmap, c) for v, c in finals.items())
    write_csv(C.RESULTS / "05_predictions" / "predictions_fsc22_clap.csv",
              cv.drop(columns=["chosen_C", "inner_scores"]))
    esc = pd.concat([pd.read_csv(UNITS / f"final_{v}.csv") for v in versions], ignore_index=True)
    write_csv(C.RESULTS / "05_predictions" / "predictions_esc50_clap.csv", esc)
    register("04_training/clap_lr_tuning.csv", "CLAP logistic regression: inner grouped-CV macro-F1 for every C, "
             "training version and outer fold; chosen C", SCRIPT, "stage4")
    register("05_predictions/predictions_fsc22_clap.csv", "FSC22 main set, out-of-fold CLAP + logistic regression "
             "predictions: every training version on every test version, all 24 class probabilities", SCRIPT, "stage4")
    register("05_predictions/predictions_esc50_clap.csv", "ESC-50 clips, final CLAP + logistic regression models "
             "(C = median over folds) per training version, every ESC-50 version", SCRIPT, "stage4")
    if leakage:
        splits = pd.read_csv(C.META / "leakage_splits.csv")
        splits = splits[splits.uid.isin(have)]
        Parallel(n_jobs=n_jobs, verbose=5)(delayed(leakage_unit)(kind, s, f, cmap, splits)
                                           for kind in ["random", "grouped"] for s in range(10))
        leak = pd.concat([pd.read_csv(UNITS / f"leak_{kind}_s{s}.csv") for kind in ["random", "grouped"]
                          for s in range(10)], ignore_index=True)
        m = f.set_index("uid")
        per_split = []
        for (kind, s), g in leak.groupby(["split_type", "seed"]):
            uids = ";".join(g.uids).split(";")
            pred = np.array(";".join(g.pred.astype(str)).split(";"), dtype=int)
            y = m.loc[uids, "cls"].map(cmap).to_numpy()
            per_split.append({"split_type": kind, "seed": s, "macro_f1": macro_f1(y, pred),
                              "accuracy": accuracy_score(y, pred), "fold_macro_f1_mean": g.macro_f1.mean()})
        ps = pd.DataFrame(per_split)
        write_csv(C.RESULTS / "03_audit" / "leakage_clap_folds.csv", leak.drop(columns=["pred", "uids"]))
        write_csv(C.RESULTS / "03_audit" / "leakage_clap_splits.csv", ps)
        summ = ps.groupby("split_type").agg(splits=("seed", "size"), macro_f1_mean=("macro_f1", "mean"),
                                            macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max"),
                                            accuracy_mean=("accuracy", "mean")).reset_index()
        gap = summ.set_index("split_type").macro_f1_mean
        summ["gap_random_minus_grouped"] = gap.get("random", np.nan) - gap.get("grouped", np.nan)
        write_csv(C.RESULTS / "03_audit" / "leakage_clap_summary.csv", summ)
        register("03_audit/leakage_clap_folds.csv", "Leakage audit per split and fold: chosen C, macro-F1, accuracy",
                 SCRIPT, "stage4")
        register("03_audit/leakage_clap_splits.csv", "Leakage audit per split (pooled over folds): macro-F1 and "
                 "accuracy for 10 random and 10 recording-grouped five-fold splits", SCRIPT, "stage4", "protocol 5.2")
        register("03_audit/leakage_clap_summary.csv", "Leakage audit summary: mean and range of macro-F1 per split "
                 "type and the random-minus-grouped gap", SCRIPT, "stage4", "protocol 5.2; RESTI audit (planned)")
        print(summ.to_string(index=False))
