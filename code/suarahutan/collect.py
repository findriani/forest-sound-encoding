"""Turn finished job outputs (runs/) into CSV files under results/04_training and 05_predictions."""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import jobs as J
from .common import register, write_csv

SCRIPT = __file__


def scenario(train, test):
    if train == "ref":
        return "reference" if test == "ref" else "A"
    return "B" if train == test else "cross"


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def run():
    table = J.load()
    m = pd.read_csv(C.META / "manifest.csv", keep_default_na=False).set_index("uid")
    curves, summary, preds = [], [], {"main24": [], "audit26": [], "final24": []}
    for job in table.to_dict("records"):
        d = C.RUNS / job["job_id"]
        fails = len(list(d.glob("fail_*.txt"))) if d.is_dir() else 0
        if not (d / "done.json").is_file():
            summary.append({**job, "state": "failed" if fails >= 2 else "not done", "failures": fails})
            continue
        info = json.loads((d / "done.json").read_text())
        summary.append({**job, "state": "done", "failures": fails,
                        **{k: v for k, v in info.items() if k not in ("job_id", "test_versions")}})
        if job["kind"] == "clap":
            continue
        log = pd.read_csv(d / "log.csv")
        curves.append(log.assign(job_id=job["job_id"])[["job_id"] + list(log.columns)])
        z = np.load(d / "preds.npz")
        classes = C.CLASSES26 if job["task"] == "audit26" else C.CLASSES24
        uids = list(z["uids"])
        for v in [k for k in z.files if k != "uids"]:
            # Full precision: ESC-50 restricts these to 13 classes and takes the argmax again, and
            # rounding can turn small probabilities into tied zeros.
            p = softmax(z[v].astype(np.float64))
            df = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
            df.insert(0, "uid", uids)
            df.insert(1, "cls", m.loc[uids, "cls"].to_numpy())
            df.insert(2, "pred", np.array(classes)[p.argmax(1)])
            df.insert(3, "correct", df.cls == df.pred)
            for i, (k, val) in enumerate([("job_id", job["job_id"]), ("model", "cnn"), ("seed", job["seed"]),
                                          ("fold", job["fold"] or "final"), ("train_version", job["train_version"]),
                                          ("test_version", v), ("scenario", scenario(job["train_version"], v))]):
                df.insert(i, k, val)
            preds[job["task"]].append(df)

    write_csv(C.RESULTS / "04_training" / "jobs_summary.csv", pd.DataFrame(summary))
    register("04_training/jobs_summary.csv", "Every Stage 3 job: settings, state, failures, best epoch, best "
             "validation macro-F1, sizes, run time, device and GPU", SCRIPT, "stage3")
    if curves:
        write_csv(C.RESULTS / "04_training" / "training_curves.csv", pd.concat(curves, ignore_index=True))
        register("04_training/training_curves.csv", "Learning curve of every CNN job: training loss, validation "
                 "loss, macro-F1 and accuracy, seconds per epoch", SCRIPT, "stage3")
    names = {"main24": ("predictions_fsc22_cnn.csv", "FSC22 main set, out-of-fold CNN predictions: every model "
                        "(seed, fold, training version) on every test version, with all 24 class probabilities"),
             "audit26": ("predictions_audit26_cnn.csv", "Shortcut audit, out-of-fold CNN predictions (26 classes, "
                         "native and 12 kHz low-pass training and test versions)"),
             "final24": ("predictions_esc50_cnn.csv", "ESC-50 clips, final CNN models trained on all FSC22 main "
                         "clips (one per training version), every ESC-50 version, all 24 class probabilities")}
    for task, frames in preds.items():
        if frames:
            name, desc = names[task]
            write_csv(C.RESULTS / "05_predictions" / name, pd.concat(frames, ignore_index=True))
            register(f"05_predictions/{name}", desc, SCRIPT, "stage3")
    print(f"collected {sum(s['state'] == 'done' for s in summary)} finished jobs")
