"""The GPU job list (Stage 3): 1 CLAP job and 86 CNN trainings, in the order workers take them."""
import pandas as pd

from . import config as C
from .common import register, write_csv

SCRIPT = __file__


def build():
    jobs = [{"job_id": "clap_all", "kind": "clap", "task": "", "train_version": "", "fold": "", "seed": "",
             "depends_on": "", "test_versions": ";".join(C.VERSIONS)}]

    def cv(task, version, fold, seed):
        tests = C.VERSION_SETS["main"] if task == "main24" else ["ref", "lp12k"]
        prefix = "main" if task == "main24" else "audit"
        return {"job_id": f"cnn_{prefix}_{version}_s{seed}_f{fold}", "kind": "cnn_cv", "task": task,
                "train_version": version, "fold": fold, "seed": seed, "depends_on": "",
                "test_versions": ";".join(tests)}

    for v in ["ref"] + C.SETTINGS:
        jobs += [cv("main24", v, k, 1) for k in range(C.FOLDS)]
    jobs += [cv("audit26", v, k, 1) for v in ["ref", "lp12k"] for k in range(C.FOLDS)]
    for seed in C.CNN_SEEDS[1:]:
        jobs += [cv("main24", "ref", k, seed) for k in range(C.FOLDS)]
    for v in ["ref"] + C.SETTINGS:
        jobs.append({"job_id": f"cnn_final_{v}_s1", "kind": "cnn_final", "task": "final24", "train_version": v,
                     "fold": "", "seed": 1,
                     "depends_on": ";".join(f"cnn_main_{v}_s1_f{k}" for k in range(C.FOLDS)),
                     "test_versions": ";".join(C.VERSION_SETS["esc"])})
    df = pd.DataFrame(jobs)
    write_csv(C.META / "job_list.csv", df)
    register("01_meta/job_list.csv", "Stage 3 job list in priority order: CLAP embeddings, CNN cross-validation "
             "(main and audit), extra seeds, final models for ESC-50", SCRIPT, "stage2")
    print(df.kind.value_counts().to_string(), f"\ntotal {len(df)}")
    return df


def load():
    return pd.read_csv(C.META / "job_list.csv", keep_default_na=False, dtype=str)
