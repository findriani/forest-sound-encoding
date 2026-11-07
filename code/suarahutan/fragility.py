"""Stage 4, exploratory: which recordings are fragile? (protocol 5.7, Scenario A)

Class level: change in recall per class against the class medians of high-frequency share and
recorded level (Spearman). Clip level: among clips the model gets right on reference audio, the
chance of becoming wrong under a setting, from a lightly penalised logistic regression on both
properties plus class indicators, with a bootstrap over recordings. Both properties are centred
within each class before standardising, so their coefficients compare clips of the same class
only (the penalised class indicators alone would let some between-class difference through).
The penalty is C = 1; C = 0.1, 10 and 100, and uncentred properties, are logged as a check.
Logged for every setting; the protocol reports 16 kHz, 8 kHz and 8-bit."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from . import config as C
from . import folds as F
from .analysis import family_inputs, load
from .common import register, write_csv

SCRIPT = __file__
N_BOOT = 2000


def hf_column(setting):
    return "hf_4k" if setting == "sr8k" else "hf_8k"


def class_level(pred, desc):
    med = desc.groupby("cls")[["hf_4k", "hf_8k", "rms_dbfs"]].median()
    rows, cors = [], []
    for model in sorted(pred.model.unique()):
        for setting in C.SETTINGS + ["pcm8_bestgain"]:
            uids, ref, st = family_inputs(pred, model, "A", setting)
            if len(uids) == 0:
                continue
            for cls, g in ref.groupby("cls"):
                r0 = float((g.pred == cls).mean())
                r1 = float((st.loc[g.index].pred == cls).mean())
                rows.append({"model": model, "setting": setting, "cls": cls, "group": C.GROUP_OF[cls], "clips": len(g),
                             "recall_ref": r0, "recall_set": r1, "recall_change": r1 - r0,
                             "hf_share_median": med.at[cls, hf_column(setting)], "hf_column": hf_column(setting),
                             "level_median_dbfs": med.at[cls, "rms_dbfs"]})
    cl = pd.DataFrame(rows)
    for (model, setting), g in cl.groupby(["model", "setting"]):
        for prop, col in [("high-frequency share", "hf_share_median"), ("recorded level", "level_median_dbfs")]:
            r = spearmanr(g[col], g.recall_change)
            cors.append({"model": model, "setting": setting, "property": prop, "spearman_rho": r.statistic,
                         "p_value": r.pvalue, "classes": len(g)})
    return cl, pd.DataFrame(cors)


PENALTIES = [0.1, 1.0, 10.0, 100.0]


def standardise(d, centre=True):
    """Log high-frequency share and level, centred within class (unless centre=False), divided by
    their pooled SD. Recomputed on every bootstrap sample."""
    out = {}
    for name, col in [("hf_z", "hf_log"), ("level_z", "level_dbfs")]:
        v = d[col] - (d.groupby("cls")[col].transform("mean") if centre else d[col].mean())
        out[name] = v / v.std()
    return pd.DataFrame(out, index=d.index)


def design(d, classes, centre=True):
    z = standardise(d, centre)
    return np.column_stack([z.hf_z, z.level_z] + [(d.cls == c).astype(float) for c in classes])


def fit(d, classes, c=1.0, centre=True):
    return LogisticRegression(C=c, max_iter=5000).fit(design(d, classes, centre), d.wrong_under_setting).coef_[0][:2]


def clip_level(pred, desc, f, n_boot=N_BOOT, seed=C.BOOT["seed"]):
    data, coefs, sens = [], [], []
    dsc = desc.set_index("uid")
    for model in sorted(pred.model.unique()):
        for setting in C.SETTINGS + ["pcm8_bestgain"]:
            uids, ref, st = family_inputs(pred, model, "A", setting)
            if len(uids) == 0:
                continue
            ok = ref.index[ref.pred == ref.cls]
            d = pd.DataFrame({"uid": ok, "cls": ref.loc[ok, "cls"].to_numpy(),
                              "rec_group": f.loc[ok, "rec_group"].to_numpy(),
                              "wrong_under_setting": (st.loc[ok, "pred"] != st.loc[ok, "cls"]).to_numpy().astype(int),
                              "hf_share": dsc.loc[ok, hf_column(setting)].to_numpy(),
                              "level_dbfs": dsc.loc[ok, "rms_dbfs"].to_numpy()})
            d["hf_log"] = np.log10(d.hf_share.clip(lower=1e-6))
            d = d.join(standardise(d))
            data.append(d.assign(model=model, setting=setting))
            classes = sorted(d.cls.unique())
            events = int(d.wrong_under_setting.sum())
            base = {"model": model, "setting": setting, "clips": len(d), "events": events}
            if events < 5 or events > len(d) - 5:
                coefs += [{**base, "term": t, "estimate": np.nan, "lo_2_5": np.nan, "hi_97_5": np.nan,
                           "note": "too few events to fit"} for t in ["hf_share (log, z)", "level (z)"]]
                continue
            est = fit(d, classes)
            rng = np.random.default_rng(seed)
            recs = d.rec_group.unique()
            by_rec = {r: g for r, g in d.groupby("rec_group")}
            boot = []
            for _ in range(n_boot):
                dd = pd.concat([by_rec[r] for r in rng.choice(recs, len(recs))], ignore_index=True)
                if 0 < dd.wrong_under_setting.sum() < len(dd):
                    boot.append(fit(dd, classes))
            boot = np.array(boot)
            for i, t in enumerate(["hf_share (log, z)", "level (z)"]):
                coefs.append({**base, "term": t, "estimate": est[i], "lo_2_5": np.percentile(boot[:, i], 2.5),
                              "hi_97_5": np.percentile(boot[:, i], 97.5), "boot_fits": len(boot),
                              "note": "log-odds per within-class SD, C = 1"})
            for c in PENALTIES:
                for centre in [True, False]:
                    e = fit(d, classes, c, centre)
                    sens.append({**base, "C": c, "centred_within_class": centre, "hf_share (log, z)": e[0],
                                 "level (z)": e[1], "main_fit": c == 1.0 and centre})
    return (pd.concat(data, ignore_index=True) if data else pd.DataFrame(), pd.DataFrame(coefs),
            pd.DataFrame(sens))


def run(n_boot=N_BOOT):
    pred = load("fsc22")
    desc = pd.read_csv(C.RESULTS / "02_audio" / "descriptors.csv")
    m = pd.read_csv(C.META / "manifest.csv", keep_default_na=False).set_index("uid")
    desc["cls"] = m.loc[desc.uid, "cls"].to_numpy()
    desc = desc[desc.uid.isin(m.index[m.set == "main"])]
    f = F.load().set_index("uid")
    out = C.RESULTS / "07_fragility"
    cl, cors = class_level(pred, desc)
    write_csv(out / "class_level.csv", cl)
    write_csv(out / "class_correlations.csv", cors)
    data, coefs, sens = clip_level(pred, desc, f, n_boot)
    write_csv(out / "clip_level_data.csv", data)
    write_csv(out / "clip_level_coefficients.csv", coefs)
    write_csv(out / "clip_level_penalty_check.csv", sens)
    register("07_fragility/clip_level_penalty_check.csv", "Clip-level coefficients for C = 0.1, 1, 10 and 100, with "
             "and without centring the properties within class (point estimates; main fit: C = 1, centred)",
             SCRIPT, "stage4")
    register("07_fragility/class_level.csv", "Scenario A, per model, setting and class: recall on reference and "
             "setting, change, class medians of high-frequency share and recorded level", SCRIPT, "stage4",
             "protocol 5.7; RESTI Figure 3 (planned: 16 kHz and 8-bit)")
    register("07_fragility/class_correlations.csv", "Spearman correlation across classes between recall change and "
             "each property, per model and setting", SCRIPT, "stage4", "protocol 5.7")
    register("07_fragility/clip_level_data.csv", "Clips correct under the reference, per model and setting: whether "
             "they become wrong, high-frequency share and level (raw, and centred within class and standardised)",
             SCRIPT, "stage4")
    register("07_fragility/clip_level_coefficients.csv", f"Penalised logistic regression (C = 1, class indicators, "
             f"properties centred within class): log-odds per within-class SD of high-frequency share (log) and "
             f"level, with {n_boot}-draw recording bootstrap intervals", SCRIPT, "stage4", "protocol 5.7")
    print(cors.to_string(index=False))
