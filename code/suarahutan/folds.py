"""Folds after the near-duplicate decisions: main 24-class folds, 26-class audit folds, inner
validation splits (all grouped by recording) and the 20 leakage-audit splits."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config as C
from . import manifest
from .common import now, register, write_csv, write_text

SCRIPT = __file__


def decisions():
    """Pairs to group (FSC22) or exclude (ESC-50): the grouped pairs of near_dup_final.csv
    (neardup-final) if present, otherwise the confirmed copies in near_dup_decisions.csv (saved by
    the listening page), otherwise those in the decision column of near_dup_pairs.csv."""
    final = C.META / "near_dup_final.csv"
    if final.is_file():
        d = pd.read_csv(final, keep_default_na=False)
        return d[d.grouped.astype(str).str.lower() == "true"]
    pairs = C.META / "near_dup_pairs.csv"
    if not pairs.is_file():
        return pd.DataFrame(columns=["uid_a", "uid_b", "pair_type", "decision"])
    d = pd.read_csv(pairs, keep_default_na=False)
    saved = C.META / "near_dup_decisions.csv"
    if saved.is_file():
        s = pd.read_csv(saved, keep_default_na=False)[["uid_a", "uid_b", "decision"]]
        d = d.drop(columns="decision").merge(s, on=["uid_a", "uid_b"], how="left").fillna({"decision": ""})
    return d[d.decision.astype(str).str.strip().str.lower() == "copy"]


def merged_groups(m, copies):
    parent = {r: r for r in m.recording}

    def find(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    rec = m.set_index("uid").recording
    for a, b in zip(copies.uid_a, copies.uid_b):
        if a.startswith("fsc22") and b.startswith("fsc22"):
            ra, rb = find(rec[a]), find(rec[b])
            parent[max(ra, rb)] = min(ra, rb)
    return m.recording.map(find)


def outer_and_inner(df, classes, prefix):
    out = pd.DataFrame(index=df.index)
    y = df.cls.map({c: i for i, c in enumerate(classes)}).to_numpy()
    g = df.rec_group.to_numpy()
    out[f"fold_{prefix}"] = -1
    sgkf = StratifiedGroupKFold(C.FOLDS, shuffle=True, random_state=C.SEED)
    for k, (tr, te) in enumerate(sgkf.split(np.zeros(len(df)), y, g)):
        out.iloc[te, out.columns.get_loc(f"fold_{prefix}")] = k
        inner = StratifiedGroupKFold(C.FOLDS, shuffle=True, random_state=C.SEED + 1 + k)
        _, va = next(inner.split(np.zeros(len(tr)), y[tr], g[tr]))
        col = np.zeros(len(df), dtype=bool)
        col[tr[va]] = True
        out[f"val_{prefix}_{k}"] = col
    return out


def build():
    m = manifest.load()
    copies = decisions()
    m["rec_group"] = merged_groups(m, copies)
    # ESC-50 exclusion is by source recording: every fragment of a flagged clip's recording goes
    esc_flagged = set(copies.uid_a[copies.pair_type == "esc50-fsc22"]) | set(copies.uid_b[copies.pair_type == "fsc22-esc50"])
    esc_copy = set(m.uid[(m.dataset == "esc50") & m.recording.isin(m.recording[m.uid.isin(esc_flagged)])])
    main = m[m.set == "main"]
    audit = m[m.set.isin(["main", "audit_only"])]
    f = m[m.set != "excluded"][["uid", "dataset", "set", "cls", "group", "recording", "rec_group"]].copy()
    f = f.join(outer_and_inner(main, C.CLASSES24, "main")).join(outer_and_inner(audit, C.CLASSES26, "audit"))
    f["esc_use"] = (f.set == "esc") & ~f.uid.isin(esc_copy)
    f["esc_primary"] = f.uid.isin(m.uid[m.esc_primary.astype(str) == "True"]) & f.esc_use
    for c in [c for c in f.columns if c.startswith("fold_")]:
        f[c] = f[c].astype("Int64")
    for c in [c for c in f.columns if c.startswith("val_")]:
        f[c] = f[c].fillna(False).astype(bool)

    mf = f[f.set == "main"]
    per_fold = mf.groupby(["cls", "fold_main"]).size().unstack(fill_value=0)
    if (per_fold == 0).any().any() or per_fold.shape != (24, C.FOLDS):
        raise SystemExit("some class is missing from a main test fold")
    for k in range(C.FOLDS):
        leak = set(mf.rec_group[mf.fold_main == k]) & set(mf.rec_group[mf.fold_main != k])
        val, tr = mf[(mf.fold_main != k) & mf[f"val_main_{k}"]], mf[(mf.fold_main != k) & ~mf[f"val_main_{k}"]]
        if leak or set(val.rec_group) & set(tr.rec_group):
            raise SystemExit(f"recording shared across splits in fold {k}")
    write_csv(C.META / "folds.csv", f)

    summ = []
    for name, df, col, classes in [("main", mf, "fold_main", C.CLASSES24),
                                   ("audit", f[f.fold_audit.notna()], "fold_audit", C.CLASSES26)]:
        for (cls, k), n in df.groupby(["cls", col]).size().items():
            summ.append({"split": name, "cls": cls, "fold": k, "clips": n,
                         "recordings": df[(df.cls == cls) & (df[col] == k)].rec_group.nunique()})
    write_csv(C.META / "fold_summary.csv", pd.DataFrame(summ))

    rows = []
    y = mf.cls.to_numpy()
    for seed in range(10):
        for kind, splitter, groups in [("random", StratifiedKFold(C.FOLDS, shuffle=True, random_state=seed), None),
                                       ("grouped", StratifiedGroupKFold(C.FOLDS, shuffle=True, random_state=seed),
                                        mf.rec_group.to_numpy())]:
            for k, (_, te) in enumerate(splitter.split(np.zeros(len(mf)), y, groups)):
                rows += [{"uid": u, "split_type": kind, "seed": seed, "fold": k} for u in mf.uid.iloc[te]]
    write_csv(C.META / "leakage_splits.csv", pd.DataFrame(rows))

    import sklearn
    write_text(C.META / "folds_built_with.txt", "\n".join([
        now(), f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}",
        "StratifiedGroupKFold assignments depend on the scikit-learn version: 1.7.2 gives very different, "
        "unbalanced folds."]) + "\n")
    register("01_meta/folds_built_with.txt", "Library versions used to build the folds", SCRIPT, "stage2")
    register("01_meta/folds.csv", "Per clip: merged recording group, main 24-class fold and inner validation flags, "
             "26-class audit fold and flags, ESC-50 use and primary flags", SCRIPT, "stage2", "protocol 5.6")
    register("01_meta/fold_summary.csv", "Clips and recordings per class and fold (main and audit)", SCRIPT, "stage2")
    register("01_meta/leakage_splits.csv", "Leakage audit: 10 random stratified and 10 recording-grouped five-fold "
             "splits of the main set (seeds 0-9)", SCRIPT, "stage2", "protocol 5.2")
    print(f"folds: main {len(mf)} clips; {len(copies)} near-duplicate pairs grouped or excluded; "
          f"ESC-50 used {int(f.esc_use.sum())}, primary {int(f.esc_primary.sum())}")
    print(mf.groupby("fold_main").agg(clips=("uid", "size"), recordings=("rec_group", "nunique")).to_string())
    return f


def load():
    f = pd.read_csv(C.META / "folds.csv")
    for c in [c for c in f.columns if c.startswith(("val_", "esc_"))]:
        f[c] = f[c].astype(str) == "True"
    return f
