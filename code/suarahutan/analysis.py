"""Stage 4: metrics, the paired bootstrap verdicts (protocol 5.6), seed spread, the band-limiting
sensitivity analysis, the ESC-50 check (protocol 5.8) and the CLAP embedding shift.

Reads results/05_predictions/*.csv; writes results/06_metrics and results/08_esc50."""
import numpy as np
import pandas as pd

from . import config as C
from . import folds as F
from . import stats as S
from .common import register, write_csv

SCRIPT = __file__
KEYS = ["model", "seed", "train_version", "test_version"]


def load(name):
    parts = []
    for model in ["cnn", "clap"]:
        p = C.RESULTS / "05_predictions" / f"predictions_{name}_{model}.csv"
        if p.is_file():
            parts.append(pd.read_csv(p, dtype={"seed": str, "fold": str}, keep_default_na=False))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def counts(y, p, classes):
    idx = {c: i for i, c in enumerate(classes)}
    yi, pi = np.array([idx[c] for c in y]), np.array([idx[c] for c in p])
    n = len(classes)
    tp = np.bincount(yi[yi == pi], minlength=n)
    return tp, np.bincount(pi, minlength=n), np.bincount(yi, minlength=n), yi, pi


def summary_row(y, p, classes):
    tp, pred, true, yi, pi = counts(y, p, classes)
    f1 = S.f1_by_class(yi, pi, len(classes))
    g = S.group_scores(f1, classes)
    return {"n": len(y), "accuracy": float(np.mean(yi == pi)), "macro_f1": g["all"][0],
            **{f"f1_{k}": v[0] for k, v in g.items() if k != "all"}}


def metrics(pred, classes, tag):
    """Overall and group scores, per-class scores and confusion counts per model, seed, train and test version."""
    overall, per_class, conf = [], [], []
    for key, g in pred.groupby(KEYS, sort=False):
        base = dict(zip(KEYS, key))
        overall.append({**base, "scenario": g.scenario.iloc[0], **summary_row(g.cls, g.pred, classes)})
        tp, npred, ntrue, _, _ = counts(g.cls, g.pred, classes)
        for i, c in enumerate(classes):
            prec = tp[i] / npred[i] if npred[i] else np.nan
            rec = tp[i] / ntrue[i] if ntrue[i] else np.nan
            per_class.append({**base, "cls": c, "group": C.GROUP_OF[c], "support": int(ntrue[i]),
                              "predicted": int(npred[i]), "precision": prec, "recall": rec,
                              "f1": 2 * tp[i] / (npred[i] + ntrue[i]) if npred[i] + ntrue[i] else np.nan})
        cm = g.groupby(["cls", "pred"]).size()
        conf += [{**base, "true": t, "pred": p, "count": int(n)} for (t, p), n in cm.items()]
    out = C.RESULTS / "06_metrics"
    write_csv(out / f"metrics_overall_{tag}.csv", pd.DataFrame(overall))
    write_csv(out / f"metrics_per_class_{tag}.csv", pd.DataFrame(per_class))
    write_csv(out / f"confusion_{tag}.csv", pd.DataFrame(conf))
    register(f"06_metrics/metrics_overall_{tag}.csv", f"{tag}: accuracy, 24-class macro-F1 and group macro-F1 for "
             "every model, seed, training version and test version (pooled out-of-fold)", SCRIPT, "stage4")
    register(f"06_metrics/metrics_per_class_{tag}.csv", f"{tag}: support, precision, recall and F1 per class",
             SCRIPT, "stage4")
    register(f"06_metrics/confusion_{tag}.csv", f"{tag}: confusion counts (true, predicted) in long format",
             SCRIPT, "stage4")
    return pd.DataFrame(overall)


def family_inputs(pred, model, scen, setting, keep=None):
    """Aligned (uids, y, p_ref, p_set) for one comparison. The reference is the reference-trained model
    on reference audio (seed 1 for the CNN); scenario A tests it on the setting, B uses the setting's model."""
    seed = "1" if model == "cnn" else ""
    d = pred[(pred.model == model) & (pred.seed.astype(str) == seed)]
    ref = d[(d.train_version == "ref") & (d.test_version == "ref")].set_index("uid")
    train = "ref" if scen == "A" else setting
    st = d[(d.train_version == train) & (d.test_version == setting)].set_index("uid")
    uids = ref.index.intersection(st.index)
    if keep is not None:
        uids = uids.intersection(keep)
    return uids, ref.loc[uids], st.loc[uids]


def verdicts(pred, keep=None, tag="", save_replicates=True):
    f = F.load().set_index("uid")
    classes = C.CLASSES24
    cmap = {c: i for i, c in enumerate(classes)}
    rows, reps = [], []
    for model in sorted(pred.model.unique()):
        for scen in ["A", "B"]:
            for setting in C.SETTINGS + (["pcm8_bestgain"] if scen == "A" else []):
                uids, ref, st = family_inputs(pred, model, scen, setting, keep)
                if len(uids) == 0:
                    continue
                y = ref.cls.map(cmap).to_numpy()
                pr, ps = ref.pred.map(cmap).to_numpy(), st.pred.map(cmap).to_numpy()
                r = S.paired_bootstrap(y, pr, ps, f.loc[uids, "rec_group"].to_numpy(), classes)
                s = S.summarise(y, pr, ps, r, classes)
                fam = "supplementary" if setting == "pcm8_bestgain" else f"{model}-{scen}-<group>"
                rows.append(s.assign(model=model, scenario=scen, setting=setting, n_clips=len(uids),
                                     family=[fam.replace("<group>", g) for g in s.group]))
                if save_replicates:  # percentiles, not all replicates (1.4 GB at 100,000 draws)
                    q = r.groupby("group").delta.quantile([x / 100 for x in C.BOOT_QUANTILES]).unstack()
                    q.columns = [f"q{x:g}".replace(".", "_") for x in C.BOOT_QUANTILES]
                    reps.append(q.reset_index().assign(model=model, scenario=scen, setting=setting,
                                                       draws=r.replicate.nunique()))
    v = pd.concat(rows, ignore_index=True)
    lead = ["model", "scenario", "setting", "group", "family", "n_clips"]
    v = v[lead + [c for c in v.columns if c not in lead]]
    out = C.RESULTS / "06_metrics"
    write_csv(out / f"verdicts{tag}.csv", v)
    combined = (v[v.group != "all"].groupby(["model", "scenario", "setting"]).verdict
                .agg(combined_verdict).reset_index(name="combined_verdict"))
    write_csv(out / f"verdicts_combined{tag}.csv", combined)
    register(f"06_metrics/verdicts{tag}.csv", "Change in group macro-F1 (setting minus reference), Bonferroni bounds "
             "(0.5 and 99.5 percentiles), other percentiles and verdict per model, scenario, setting and group"
             + (" (" + tag.strip("_") + ")" if tag else ""), SCRIPT, "stage4", "" if tag else "RESTI Table 3 (planned)")
    register(f"06_metrics/verdicts_combined{tag}.csv", "Combined verdict: acceptable for all three groups, too much "
             "loss in at least one group, or acceptance not established for all groups", SCRIPT, "stage4")
    if save_replicates and reps:
        lead = ["model", "scenario", "setting", "group", "draws"]
        q = pd.concat(reps, ignore_index=True)
        write_csv(out / f"bootstrap_delta_quantiles{tag}.csv", q[lead + [c for c in q.columns if c not in lead]])
        register(f"06_metrics/bootstrap_delta_quantiles{tag}.csv", f"Percentiles (0.05 to 99.95) of the change in "
                 f"group macro-F1 over {C.BOOT['n']} paired bootstrap draws, per model, scenario, setting and group; "
                 f"every draw can be regenerated from the fixed seed", SCRIPT, "stage4")
    return v


def combined_verdict(s):
    if (s == "Acceptable").all():
        return "Acceptable for all three groups"
    if (s == "Too much loss").any():
        return "Too much loss in at least one group"
    return "Acceptance not established for all groups"


def seed_spread(overall):
    d = overall[(overall.model == "cnn") & (overall.train_version == "ref")]
    cols = ["macro_f1", "f1_animal", "f1_environment", "f1_human", "accuracy"]
    out = d.groupby("test_version")[cols].agg(["mean", "min", "max", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    out["seeds"] = d.groupby("test_version").seed.nunique().to_numpy()
    write_csv(C.RESULTS / "06_metrics" / "seed_spread_cnn_reference.csv", out)
    register("06_metrics/seed_spread_cnn_reference.csv", "CNN trained on reference audio with three seeds: mean, "
             "range and SD of each score per test version", SCRIPT, "stage4", "protocol 5.6")


def esc50(esc, fsc):
    """13-class question: ESC-50 (all retained and primary) next to FSC22 restricted to the same 13 classes."""
    f = F.load().set_index("uid")
    rows = []
    for name, d, subsets in [("ESC-50", esc, {"all": None, "primary": set(f.index[f.esc_primary])}),
                             ("FSC22", fsc[fsc.cls.isin(C.CLASSES13)], {"13 classes": None})]:
        if d.empty:
            continue
        p13 = d[[f"p_{c}" for c in C.CLASSES13]].to_numpy().argmax(1)
        d = d.assign(pred13=np.array(C.CLASSES13)[p13])
        for sub, keep in subsets.items():
            dd = d if keep is None else d[d.uid.isin(keep)]
            for key, g in dd.groupby(KEYS, sort=False):
                rows.append({"dataset": name, "subset": sub, **dict(zip(KEYS, key)),
                             **summary_row(g.cls, g.pred13, C.CLASSES13)})
    out = pd.DataFrame(rows)
    write_csv(C.RESULTS / "08_esc50" / "esc50_13class_metrics.csv", out)
    register("08_esc50/esc50_13class_metrics.csv", "13-class scores (predictions restricted to the 13 shared "
             "classes): ESC-50 all retained and primary clips, and FSC22 out-of-fold on the same classes", SCRIPT,
             "stage4", "protocol 5.8")
    return out


def shortcut_audit():
    """Protocol 5.2: does the CNN use the sample-rate cue? Handsaw-or-Chainsaw versus other, for the native
    model, the 12 kHz low-pass model, and the native model on low-passed clips of the other 24 classes."""
    p = C.RESULTS / "05_predictions" / "predictions_audit26_cnn.csv"
    if not p.is_file():
        return
    d = pd.read_csv(p, keep_default_na=False)
    hc = ["Handsaw", "Chainsaw"]
    tests = {"native model, native audio": ("ref", "ref", None),
             "12 kHz low-pass model, low-pass audio": ("lp12k", "lp12k", None),
             "native model, low-pass audio (other 24 classes only)": ("ref", "lp12k", "other")}
    conf, summ = [], []
    for name, (tr, te, only) in tests.items():
        g = d[(d.train_version == tr) & (d.test_version == te)]
        if only == "other":
            g = g[~g.cls.isin(hc)]
        if g.empty:
            continue
        actual = np.where(g.cls.isin(hc), "Handsaw or Chainsaw", "other")
        pred = np.where(g.pred.isin(hc), "Handsaw or Chainsaw", "other")
        for (a, b), n in pd.crosstab(actual, pred).stack().items():
            conf.append({"comparison": name, "actual": a, "predicted": b, "clips": int(n)})
        pos = actual == "Handsaw or Chainsaw"
        sens = float(np.mean(pred[pos] == actual[pos])) if pos.any() else np.nan
        spec = float(np.mean(pred[~pos] == actual[~pos])) if (~pos).any() else np.nan
        full = summary_row(g.cls, g.pred, C.CLASSES26) if only is None else {}
        summ.append({"comparison": name, "clips": len(g), "sensitivity": sens, "specificity": spec,
                     "balanced_accuracy": np.nanmean([sens, spec]),
                     "other_labelled_handsaw_or_chainsaw": float(np.mean(pred[~pos] != "other")) if (~pos).any() else np.nan,
                     "macro_f1_26": full.get("macro_f1", np.nan), "accuracy_26": full.get("accuracy", np.nan)})
    write_csv(C.RESULTS / "03_audit" / "shortcut_cnn_confusion.csv", pd.DataFrame(conf))
    write_csv(C.RESULTS / "03_audit" / "shortcut_cnn_summary.csv", pd.DataFrame(summ))
    register("03_audit/shortcut_cnn_confusion.csv", "Shortcut audit, CNN: Handsaw-or-Chainsaw versus other "
             "confusion counts for the native model, the 12 kHz low-pass model, and the native model on low-passed "
             "clips of the other classes", SCRIPT, "stage4", "protocol 5.2")
    register("03_audit/shortcut_cnn_summary.csv", "Shortcut audit, CNN: sensitivity, specificity, balanced accuracy, "
             "share of other-class clips labelled Handsaw or Chainsaw, 26-class macro-F1", SCRIPT, "stage4",
             "protocol 5.2; RESTI audit (planned)")


def embedding_shift():
    rows = []
    for ds in ["fsc22", "esc50"]:
        ref_p = C.EMB / f"clap_{ds}_ref.npy"
        if not ref_p.is_file():
            continue
        ids = (C.EMB / f"clap_{ds}_ref.uids.txt").read_text().split()
        ref = np.load(ref_p)
        ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        for v in C.CLAP_VERSIONS["main" if ds == "fsc22" else "esc"]:
            p = C.EMB / f"clap_{ds}_{v}.npy"
            if v == "ref" or not p.is_file():
                continue
            vid = (C.EMB / f"clap_{ds}_{v}.uids.txt").read_text().split()
            e = pd.DataFrame(np.load(p), index=vid).loc[ids].to_numpy()
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            rows.append(pd.DataFrame({"uid": ids, "version": v, "cosine_to_ref": (ref * e).sum(1)}))
    if rows:
        write_csv(C.RESULTS / "06_metrics" / "clap_embedding_shift.csv", pd.concat(rows, ignore_index=True))
        register("06_metrics/clap_embedding_shift.csv", "Per clip and version: cosine similarity between the CLAP "
                 "embedding of the version and of the reference", SCRIPT, "stage4")


def planned():
    """(dataset, model, seed, train version, test version, clips expected) for every planned comparison."""
    f = F.load()
    main, audit = set(f.uid[f.fold_main.notna()]), set(f.uid[f.fold_audit.notna()])
    esc = set(f.uid[f.esc_use])
    out = []
    for model, seed in [("cnn", "1"), ("clap", "")]:
        pairs = ([("ref", "ref")] + [("ref", s) for s in C.SETTINGS + ["pcm8_bestgain"]]
                 + [(s, s) for s in C.SETTINGS])
        out += [("fsc22", model, seed, tr, te, main) for tr, te in pairs]
        out += [("esc50", model, seed, tr, te, esc) for tr, te in pairs if te != "pcm8_bestgain"]
    for seed in [str(s) for s in C.CNN_SEEDS[1:]]:
        out += [("fsc22", "cnn", seed, "ref", te, main) for te in ["ref"] + C.SETTINGS]
    out += [("audit26", "cnn", "1", tr, te, audit) for tr, te in [("ref", "ref"), ("lp12k", "lp12k"),
                                                                   ("ref", "lp12k")]]
    return out


def coverage(partial=False):
    """Every planned comparison must have exactly one prediction for every clip it covers. Writes
    06_metrics/coverage.csv; stops (unless partial, for tests) when anything is missing."""
    preds = {name: load(name) for name in ["fsc22", "esc50", "audit26"]}
    rows = []
    for ds, model, seed, tr, te, expected in planned():
        p = preds[ds]
        got = (p[(p.model == model) & (p.seed.astype(str) == seed) & (p.train_version == tr) & (p.test_version == te)]
               .uid if not p.empty else pd.Series(dtype=str))
        rows.append({"dataset": ds, "model": model, "seed": seed, "train_version": tr, "test_version": te,
                     "expected": len(expected), "found": len(set(got) & expected),
                     "missing": len(expected - set(got)), "duplicates": int(len(got) - got.nunique()),
                     "unexpected": len(set(got) - expected)})
    cov = pd.DataFrame(rows)
    cov["complete"] = (cov.missing == 0) & (cov.duplicates == 0) & (cov.unexpected == 0)
    write_csv(C.RESULTS / "06_metrics" / "coverage.csv", cov)
    register("06_metrics/coverage.csv", "Prediction coverage of every planned comparison (dataset, model, seed, "
             "training and test version): clips expected, found, missing, duplicated", SCRIPT, "stage4")
    bad = cov[~cov.complete]
    print(f"coverage: {len(cov) - len(bad)} of {len(cov)} planned comparisons complete", flush=True)
    if len(bad) and not partial:
        raise SystemExit(f"{len(bad)} planned comparisons are incomplete, e.g.\n"
                         f"{bad.head(5).to_string(index=False)}\nsee results/06_metrics/coverage.csv")
    return cov


def run(bootstrap=True, partial=False):
    coverage(partial)
    fsc = load("fsc22")
    overall = metrics(fsc, C.CLASSES24, "fsc22")
    if (fsc.model == "cnn").any():
        seed_spread(overall)
    if bootstrap:
        verdicts(fsc)
        m = pd.read_csv(C.META / "manifest.csv", keep_default_na=False)
        full = set(m.uid[(m.set == "main") & (m.band == "full")])
        verdicts(fsc, keep=full, tag="_fullband_only", save_replicates=False)
    esc = load("esc50")
    if not esc.empty:
        metrics(esc, C.CLASSES24, "esc50")
        esc50(esc, fsc)
    shortcut_audit()
    embedding_shift()
