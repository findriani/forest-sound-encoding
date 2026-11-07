"""Check of the CNN's Scenario A loss at 32 kHz (Stage 4 review, point 2), using the saved seed-1
reference models and the cached features; no retraining. Runs on CPU.

1. Features: reference and 32 kHz log-mel on the same clips, per mel band, before and after each
   fold's normalisation, and how often 32 kHz values fall below anything seen in training.
2. Band swap: predictions on reference features whose bands reaching above 15 kHz are taken from
   the 32 kHz version, and the reverse. If the swap alone reproduces the loss, the removed bands
   cause it; if the reverse swap restores the reference scores, the rest of the spectrum does not."""
import os

import numpy as np
import pandas as pd
import torch

from . import audio as A
from . import cnn
from . import config as C
from . import stats as S
from .common import register, write_csv, write_text

SCRIPT = __file__
KEPT_HZ, REMOVED_HZ = 15000, 16000
SETTING = "sr32k"


def band_table():
    w = A.mel_filterbank()
    f = np.fft.rfftfreq(C.N_FFT, 1 / C.SR)
    lo = np.array([f[r > 0].min() for r in w])
    hi = np.array([f[r > 0].max() for r in w])
    group = np.where(hi <= KEPT_HZ, "below 15 kHz", np.where(lo >= REMOVED_HZ, "above 16 kHz", "15 to 16 kHz"))
    return pd.DataFrame({"band": np.arange(len(w)), "lo_hz": lo, "hi_hz": hi, "group": group})


def load_model(job_id):
    w = torch.load(C.RUNS / job_id / "weights_fp16.pt", map_location="cpu", weights_only=False)
    m = cnn.build_model(len(w["classes"]), 1, pretrained=False)
    m.load_state_dict({k: v.float() for k, v in w["state"].items()})
    return m.eval(), w["mu"].float(), w["sd"].float(), list(w["classes"])


@torch.no_grad()
def predict(model, mu, sd, x, bs=64):
    return torch.cat([model(((x[s:s + bs].float() - mu) / sd).unsqueeze(1)) for s in range(0, len(x), bs)]).numpy()


def scores(y, p, classes):
    g = S.group_scores(S.f1_by_class(y, p, len(classes)), classes)
    return {"macro_f1": float(g["all"][0]), **{f"f1_{k}": float(v[0]) for k, v in g.items() if k != "all"},
            "accuracy": float(np.mean(y == p))}


def run():
    torch.set_num_threads(os.cpu_count())
    bands = band_table()
    top = torch.tensor((bands.group != "below 15 kHz").to_numpy())
    keys = ["abs_log", "diff_log", "abs_z", "z_ref", "z_set", "below_set", "below_ref", "p1_set", "p1_ref"]
    sums = {k: np.zeros(len(bands)) for k in keys}
    train_min, n_values, rows, folds_used = np.full(len(bands), np.inf), 0, [], []
    for k in range(C.FOLDS):
        job_id = f"cnn_main_ref_s1_f{k}"
        if not (C.RUNS / job_id / "weights_fp16.pt").is_file():
            print(f"{job_id}: no saved model, fold skipped", flush=True)
            continue
        folds_used.append(k)
        model, mu, sd, classes = load_model(job_id)
        _, tr, _, _, te = cnn.splits({"task": "main24", "kind": "cnn_cv", "fold": k, "train_version": "ref"})
        x_tr = cnn.feature_rows("fsc22", "ref", list(tr.uid)).float()
        z_tr = ((x_tr - mu) / sd).permute(1, 0, 2).reshape(len(bands), -1)
        z_tr_min = z_tr.amin(dim=1).numpy()
        p1 = z_tr.kthvalue(max(1, int(0.01 * z_tr.shape[1])), dim=1).values[None, :, None]
        del x_tr, z_tr
        x_ref = cnn.feature_rows("fsc22", "ref", list(te.uid)).float()
        x_set = cnn.feature_rows("fsc22", SETTING, list(te.uid)).float()
        z_ref, z_set = (x_ref - mu) / sd, (x_set - mu) / sd
        lim = torch.from_numpy(z_tr_min)[None, :, None]
        for key, t in [("abs_log", (x_set - x_ref).abs()), ("diff_log", x_set - x_ref), ("abs_z", (z_set - z_ref).abs()),
                       ("z_ref", z_ref), ("z_set", z_set), ("below_set", (z_set < lim).float()),
                       ("below_ref", (z_ref < lim).float()), ("p1_set", (z_set < p1).float()),
                       ("p1_ref", (z_ref < p1).float())]:
            sums[key] += t.sum(dim=(0, 2)).numpy()
        n_values += x_ref.shape[0] * x_ref.shape[2]
        train_min = np.minimum(train_min, z_tr_min)
        mask = top[None, :, None]
        conditions = {"reference": x_ref, "32 kHz": x_set,
                      "reference, bands above 15 kHz from 32 kHz": torch.where(mask, x_set, x_ref),
                      "32 kHz, bands above 15 kHz from reference": torch.where(mask, x_ref, x_set)}
        cmap = {c: i for i, c in enumerate(classes)}
        for name, x in conditions.items():
            p = predict(model, mu, sd, x).argmax(1)
            rows.append(pd.DataFrame({"fold": k, "uid": te.uid.to_numpy(), "cls": te.cls.to_numpy(),
                                      "y": te.cls.map(cmap).to_numpy(), "condition": name, "p": p,
                                      "pred": np.array(classes)[p]}))
        print(f"fold {k}: {len(te)} clips", flush=True)
    if not folds_used:
        raise SystemExit("no saved seed-1 reference models found")

    for key, v in sums.items():
        bands[key] = v / n_values
    bands = bands.rename(columns={"abs_log": "mean_abs_diff_log", "diff_log": "mean_diff_log",
                                  "abs_z": "mean_abs_diff_z", "z_ref": "mean_z_reference", "z_set": "mean_z_32k",
                                  "below_set": "share_32k_below_training_min", "below_ref": "share_ref_below_training_min",
                                  "p1_set": "share_32k_below_training_p1", "p1_ref": "share_ref_below_training_p1"})
    bands["training_min_z"] = train_min
    by_group = (bands.groupby("group")[[c for c in bands.columns if c.startswith(("mean_", "share_"))]].mean()
                .join(bands.groupby("group").band.agg(bands="count", first="min", last="max")))

    pred = pd.concat(rows, ignore_index=True)
    saved = pd.read_csv(C.RESULTS / "05_predictions" / "predictions_fsc22_cnn.csv",
                        usecols=["seed", "train_version", "test_version", "uid", "pred"])
    saved = saved[(saved.seed == 1) & (saved.train_version == "ref")]
    ref_pred = pred[pred.condition == "reference"].set_index("uid").pred
    summary = []
    for name, g in pred.groupby("condition", sort=False):
        row = {"condition": name, "clips": len(g), **scores(g.y.to_numpy(), g.p.to_numpy(), classes),
               "share_predicted_lion": float((g.pred == "Lion").mean()),
               "agreement_with_reference_condition": float((g.set_index("uid").pred == ref_pred).mean())}
        tv = {"reference": "ref", "32 kHz": SETTING}.get(name)
        if tv:
            s = saved[saved.test_version == tv].set_index("uid").pred.reindex(g.uid)
            row["agreement_with_saved_gpu_predictions"] = float((s.to_numpy() == g.pred.to_numpy()).mean())
        summary.append(row)
    summary = pd.DataFrame(summary)

    out = C.RESULTS / "03_audit"
    write_csv(out / "cnn_band_diagnostic_bands.csv", bands)
    write_csv(out / "cnn_band_diagnostic_conditions.csv", summary)
    write_csv(out / "cnn_band_diagnostic_predictions.csv", pred.drop(columns=["y", "p"]))
    text = (f"CNN band diagnostic, seed-1 reference models, folds {folds_used}, {SETTING} against reference\n\n"
            f"Per band group (means over bands; log units are natural-log mel power):\n{by_group.round(4).to_string()}\n\n"
            f"Predictions:\n{summary.round(4).to_string(index=False)}\n")
    write_text(out / "cnn_band_diagnostic.txt", text)
    for rel, desc in [
        ("03_audit/cnn_band_diagnostic_bands.csv", "CNN diagnostic, per mel band: reference against 32 kHz features "
         "on the same clips, before and after each fold's normalisation; share of values below the training minimum "
         "and below the training 1st percentile of that band"),
        ("03_audit/cnn_band_diagnostic_conditions.csv", "CNN diagnostic: scores of the seed-1 reference models on "
         "reference, 32 kHz and band-swapped features (bands above 15 kHz exchanged), and agreement with saved predictions"),
        ("03_audit/cnn_band_diagnostic_predictions.csv", "CNN diagnostic: prediction per clip and condition"),
        ("03_audit/cnn_band_diagnostic.txt", "CNN diagnostic summary")]:
        register(rel, desc, SCRIPT, "stage4", "Stage 4 review, point 2")
    print(text)
