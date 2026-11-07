"""End-to-end test on a few chunks (Stage 0 on the laptop; the Stage 1 dry run on the CPU pod).

Checks: preprocessing stopped partway and resumed; a chunk redone gives identical arrays; packing and
the quality checks, and a failed check stopping the packing; CLAP plumbing and the CLAP check with a
stand-in model; near-duplicate list (including the file-name pair); folds; the full job list; a CNN
job stopped after one epoch and restarted in a new process gives the same predictions as an
uninterrupted run; the supervisor on a small job list (with a dependent final model) while one
worker is killed mid-job; collect, at full precision; bootstrap self-test; the coverage check; the
Stage 4 analysis commands (CLAP classifiers and leakage audit, metrics and verdicts, fragility, figures).

Usage: python code/tests/stage0_test.py WORK_DIR [--workers 4] [--fresh]
Results go to WORK_DIR/results, never to the project's results folder."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
PROJECT = CODE.parent
CHUNKS = ["main_000", "main_020", "main_040", "main_060", "audit_only_000", "esc_000"]


def kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    p.wait()


def kill_hard(pid):
    """End one process at once, without clean-up (SIGKILL; TerminateProcess on Windows)."""
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--real-clap", action="store_true", help="also run the CLAP check with the real model (pod)")
    ap.add_argument("--device", default="cpu", help="device for the CNN restart check (cuda on a GPU pod)")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    if a.fresh:
        shutil.rmtree(work, ignore_errors=True)
    res = work / "results"
    (res / "01_meta").mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROJECT / "results" / "00_precheck", res / "00_precheck", dirs_exist_ok=True)
    shutil.copy(PROJECT / "results" / "01_meta" / "manifest.csv", res / "01_meta" / "manifest.csv")
    env = dict(os.environ, SH_ROOT=str(work), SH_RESULTS=str(res), PYTHONPATH=str(CODE))
    report, t_all = [], time.time()

    def sh(*args, check=True, **extra):
        cmd = [sys.executable, "-m", "suarahutan", *map(str, args)]
        print("\n$ suarahutan " + " ".join(map(str, args)), flush=True)
        r = subprocess.run(cmd, env={**env, **{k: str(v) for k, v in extra.items()}})
        if check and r.returncode:
            raise SystemExit(f"command failed: {' '.join(map(str, args))}")
        return r.returncode

    def note(step, ok, detail=""):
        report.append(f"[{'PASS' if ok else 'FAIL'}] {step}: {detail}")
        print(report[-1], flush=True)

    chunks_dir = work / "chunks"
    # 1. preprocessing: stop partway, then resume
    if not all((chunks_dir / f"{c}.measures.csv").is_file() for c in CHUNKS):
        kw = {} if os.name == "nt" else {"start_new_session": True}
        p = subprocess.Popen([sys.executable, "-m", "suarahutan", "preprocess", "--workers", str(a.workers),
                              "--chunks", ",".join(CHUNKS)], env=env, **kw)
        t0 = time.time()
        while not list(chunks_dir.glob("*.measures.csv")) and time.time() - t0 < 900 and p.poll() is None:
            time.sleep(1)
        kill_tree(p)
        before = len(list(chunks_dir.glob("*.measures.csv")))
        sh("preprocess", "--workers", a.workers, "--chunks", ",".join(CHUNKS))
        after = sum((chunks_dir / f"{c}.measures.csv").is_file() for c in CHUNKS)
        note("preprocess stopped and resumed", after == len(CHUNKS),
             f"{before} chunk(s) done when stopped, {after}/{len(CHUNKS)} after resuming; {time.time() - t0:.0f} s")

    # 2. a redone chunk gives identical arrays
    c = CHUNKS[1]
    old = {f: dict(np.load(chunks_dir / f"{c}.{f}.npz")) for f in ["logmel", "wav48"]}
    old_meas = pd.read_csv(chunks_dir / f"{c}.measures.csv")
    for f in chunks_dir.glob(f"{c}.*"):
        f.unlink()
    sh("preprocess", "--workers", 1, "--chunks", c)
    new = {f: dict(np.load(chunks_dir / f"{c}.{f}.npz")) for f in ["logmel", "wav48"]}
    same = all(np.array_equal(old[f][k], new[f][k]) for f in old for k in old[f])
    new_meas = pd.read_csv(chunks_dir / f"{c}.measures.csv")
    same_meas = np.allclose(old_meas.select_dtypes("number"), new_meas.select_dtypes("number"), equal_nan=True)
    note("redone chunk is identical", same and same_meas, f"{c}: arrays {same}, measures {same_meas}")

    # 3. pack and quality checks; then one measure made to fail, which must stop the packing
    sh("pack", "--partial")
    qc = (res / "02_audio" / "qc_report.txt").read_text(encoding="utf-8")
    note("quality-check report", "OVERALL: PASS" in qc, "see results/02_audio/qc_report.txt")
    mpath = chunks_dir / f"{CHUNKS[0]}.measures.csv"
    original = mpath.read_bytes()
    bad = pd.read_csv(mpath)
    bad.loc[bad.index[bad.cutoff_hz.notna()][0], "leak_db"] = -20.0
    bad.to_csv(mpath, index=False)
    code = sh("pack", "--partial", check=False)
    failed = "OVERALL: FAIL" in (res / "02_audio" / "qc_report.txt").read_text(encoding="utf-8")
    mpath.write_bytes(original)
    sh("pack", "--partial")
    passed = "OVERALL: PASS" in (res / "02_audio" / "qc_report.txt").read_text(encoding="utf-8")
    note("failed quality check stops packing", code == 2 and failed and passed,
         f"one clip's energy above the cutoff set to -20 dB: exit code {code}, report FAIL {failed}; "
         f"restored: PASS {passed}")

    # 4. CLAP plumbing and check (stand-in model), near-duplicates, folds, job list
    sh("clap", "--fake", "--partial")
    code = sh("clap-check", "--fake", check=False)
    txt = (res / "01_meta" / "clap_check_fake.txt").read_text(encoding="utf-8")
    note("CLAP check (stand-in model)", code == 0 and "OVERALL: PASS" in txt,
         "; ".join(l for l in txt.splitlines() if "float path keeps" in l or "[FAIL]" in l))
    if a.real_clap:
        code = sh("clap-check", check=False)
        txt = (res / "01_meta" / "clap_check.txt").read_text(encoding="utf-8")
        note("CLAP check (real model)", code == 0 and "OVERALL: PASS" in txt,
             "; ".join(l for l in txt.splitlines() if l.startswith(("[FAIL]", "[INFO] zero-shot"))
                       or "float path keeps" in l))
    sh("neardup", "--top", 20)
    nd = pd.read_csv(res / "01_meta" / "near_dup_pairs.csv", keep_default_na=False)
    pair = {"fsc22:7_10758", "fsc22:7_10774"}
    forced = any({a, b} == pair for a, b in zip(nd.uid_a, nd.uid_b))
    note("near-duplicate list includes the TreeFalling file-name pair", forced,
         f"{len(nd)} pairs, by reason {nd.reason.value_counts().to_dict()}")
    sh("folds")
    sh("jobs")
    jl = pd.read_csv(res / "01_meta" / "job_list.csv", dtype=str, keep_default_na=False)
    note("job list", len(jl) == 87, f"{len(jl)} jobs: {jl.kind.value_counts().to_dict()}")

    # 5. CNN job stopped after epoch 1, restarted in a new process, against an uninterrupted run
    code = sh("cnn-check", "--device", a.device, "--epochs", 3, check=False)
    txt = (res / "01_meta" / f"cnn_check_{'gpu' if a.device.startswith('cuda') else 'cpu'}.txt").read_text(
        encoding="utf-8")
    note("CNN stopped after epoch 1 and restarted", code == 0 and "OVERALL: PASS" in txt,
         "; ".join(l.split(": ", 1)[1] for l in txt.splitlines() if l.startswith(("[PASS]", "[FAIL]"))))

    # 6. supervisor on a small list with a dependent final model; one worker killed mid-job
    def write_jobs(rows):
        pd.DataFrame(rows).to_csv(res / "01_meta" / "job_list.csv", index=False)

    shutil.rmtree(work / "runs", ignore_errors=True)
    shutil.rmtree(work / "logs", ignore_errors=True)
    rows = [{"job_id": j, **jl.set_index("job_id").loc[j].to_dict()}
            for j in ["cnn_main_ref_s1_f0", "cnn_main_ref_s1_f1", "cnn_main_sr16k_s1_f0", "cnn_audit_ref_s1_f0"]]
    final = {"job_id": "cnn_final_ref_s1", **jl.set_index("job_id").loc["cnn_final_ref_s1"].to_dict()}
    final["depends_on"] = "cnn_main_ref_s1_f0;cnn_main_ref_s1_f1"
    write_jobs(rows + [final])
    t0 = time.time()
    print("\n$ suarahutan supervise --workers 2 (one worker killed after its first checkpoint)", flush=True)
    sup = subprocess.Popen([sys.executable, "-m", "suarahutan", "supervise", "--workers", "2", "--idle-minutes",
                            "10"], env={**env, "SH_TEST_EPOCHS": "2", "SH_CKPT_EVERY_S": "0", "SH_POLL_S": "5"})
    victim = None
    while victim is None and sup.poll() is None and time.time() - t0 < 1200:
        for r in rows:
            d = work / "runs" / r["job_id"]
            if (d / "checkpoint.pt").is_file() and (d / "claim.json").is_file():
                try:
                    pid = json.loads((d / "claim.json").read_text())["pid"]
                except Exception:
                    continue
                kill_hard(pid)
                victim = r["job_id"]
                print(f"[test] killed worker process {pid} while it ran {victim}", flush=True)
                break
        time.sleep(0.5)
    sup.wait(timeout=1800)
    done = [(work / "runs" / r["job_id"] / "done.json").is_file() for r in rows + [final]]
    note("supervisor", sup.returncode == 0 and all(done),
         f"{sum(done)}/{len(done)} jobs done in {time.time() - t0:.0f} s")
    if victim:
        vd = work / "runs" / victim
        fails = sorted(vd.glob("fail_*.txt"))
        epochs = list(pd.read_csv(vd / "log.csv").epoch) if (vd / "log.csv").is_file() else []
        logs = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (work / "logs").glob("worker_*.log"))
        resumed = f"{victim}: resumed after epoch 1" in logs
        note("worker killed mid-job", len(fails) == 1 and "exit code" in fails[0].read_text(encoding="utf-8")
             and (vd / "done.json").is_file() and not (vd / "claim.json").exists() and epochs == [1, 2] and resumed,
             f"{victim}: claim released, {len(fails)} failure recorded, resumed from its checkpoint {resumed}, "
             f"epochs logged {epochs}")
    else:
        note("worker killed mid-job", False, "no running job with a checkpoint was seen")
    sh("status")
    preds = res / "05_predictions" / "predictions_fsc22_cnn.csv"
    ok = preds.is_file() and (res / "05_predictions" / "predictions_esc50_cnn.csv").is_file()
    pc = pd.read_csv(preds) if preds.is_file() else pd.DataFrame()
    exact = False
    if ok:
        z = np.load(work / "runs" / "cnn_main_ref_s1_f1" / "preds.npz")
        g = pc[(pc.job_id == "cnn_main_ref_s1_f1") & (pc.test_version == "ref")].set_index("uid")
        p = softmax(z["ref"].astype(np.float64))
        exact = np.allclose(g.loc[list(z["uids"]), [c for c in pc.columns if c.startswith("p_")]].to_numpy(), p,
                            rtol=1e-12, atol=0)
    note("collect", ok and exact, f"{len(pc)} FSC22 prediction rows; probabilities equal the job's float64 "
                                  f"softmax to 12 significant digits {exact}")

    # 7. bootstrap self-test (real FSC22 recordings, fake predictions)
    code = sh("bootstrap-selftest", "--out", res / "06_metrics", check=False)
    txt = (res / "06_metrics" / "bootstrap_selftest.txt").read_text()
    note("bootstrap self-test", code == 0 and txt.startswith("PASS"), txt.splitlines()[0])

    # 8. Stage 4 analysis on the test outputs (stand-in CLAP embeddings, short CNN runs). The subset is
    # incomplete, so without --partial the CLAP classifiers and the analysis must refuse to run.
    strict = [sh("clap-lr", check=False)]
    codes = [sh("clap-lr", "--jobs", a.workers, "--partial", check=False)]
    strict.append(sh("analyse", "--no-bootstrap", check=False))
    cov = pd.read_csv(res / "06_metrics" / "coverage.csv")
    note("incomplete coverage stops Stage 4", all(strict) and (~cov.complete).any(),
         f"exit codes {strict}; {int((~cov.complete).sum())} of {len(cov)} planned comparisons incomplete "
         "in the test subset")
    codes += [sh("analyse", "--partial", check=False), sh("fragility", "--boot", 200, check=False),
              sh("figures", check=False)]
    files = [res / "03_audit" / "leakage_clap_summary.csv", res / "03_audit" / "shortcut_cnn_summary.csv",
             res / "06_metrics" / "verdicts.csv", res / "08_esc50" / "esc50_13class_metrics.csv",
             res / "07_fragility" / "clip_level_coefficients.csv",
             res / "07_fragility" / "clip_level_penalty_check.csv", res / "figures" / "fig2_change_vs_storage.png"]
    note("Stage 4 analysis", not any(codes) and all(p.is_file() for p in files),
         f"exit codes {codes}; missing: {[p.name for p in files if not p.is_file()]}")

    text = "\n".join([f"Stage 0 test, {time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t_all:.0f} s"] + report)
    (work / "stage0_test_report.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    if any(r.startswith("[FAIL]") for r in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
