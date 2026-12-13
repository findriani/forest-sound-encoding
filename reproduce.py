#!/usr/bin/env python3
"""One entry point for checking the results of the paper.

Everything this script makes goes into the folder `reproduced/`, so the published results stay untouched.
Run `python reproduce.py --help` for the list of commands, and see README.md for what each one means.
"""
import argparse
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
OUT = REPO / "reproduced"
OUT_RESULTS = OUT / "results"
OUT_WORK = OUT / "work"
DATA = REPO / "data"
EXTRAS = REPO / "extras"
PRED = RESULTS / "05_predictions"

RELEASE_URL = "https://github.com/findriani/forest-sound-encoding/releases/download/v1.0.0"
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
FSC22_PAGE = "https://www.kaggle.com/datasets/irmiot22/fsc22-dataset"

# Numbers count as the same if they differ by less than this. It only absorbs rounding in the last digits.
TOLERANCE = 1e-9

# What each step can reproduce, for the comparison with the published files
CLASSIFIER_FILES = ["04_training/clap_lr_tuning.csv", "05_predictions/predictions_fsc22_clap.csv",
                    "05_predictions/predictions_esc50_clap.csv", "03_audit/leakage_clap_folds.csv",
                    "03_audit/leakage_clap_splits.csv", "03_audit/leakage_clap_summary.csv"]
STATISTICS_FILES = ["06_metrics/" + n for n in (
    "bootstrap_delta_quantiles.csv", "clap_embedding_shift.csv", "confusion_esc50.csv", "confusion_fsc22.csv",
    "coverage.csv", "metrics_overall_esc50.csv", "metrics_overall_fsc22.csv", "metrics_per_class_esc50.csv",
    "metrics_per_class_fsc22.csv", "seed_spread_cnn_reference.csv", "verdicts.csv", "verdicts_combined.csv",
    "verdicts_combined_fullband_only.csv", "verdicts_fullband_only.csv")] + [
    "03_audit/shortcut_cnn_confusion.csv", "03_audit/shortcut_cnn_summary.csv", "08_esc50/esc50_13class_metrics.csv",
    "07_fragility/class_correlations.csv", "07_fragility/class_level.csv", "07_fragility/clip_level_coefficients.csv",
    "07_fragility/clip_level_data.csv", "07_fragility/clip_level_penalty_check.csv"]
# Result files behind Table 3 and Figure 4 of the paper, each made from saved results by one short script
TABLE_SCRIPTS = {"code/storage_decision_table.py": "06_metrics/storage_decision_table.csv",
                 "code/group_confusion.py": "06_metrics/group_confusion.csv"}
STATISTICS_FILES += list(TABLE_SCRIPTS.values())
BAND_TEST_FILES = ["03_audit/cnn_band_diagnostic_bands.csv", "03_audit/cnn_band_diagnostic_conditions.csv",
                   "03_audit/cnn_band_diagnostic_predictions.csv"]


def say(text=""):
    print(text, flush=True)


def title(text):
    say(f"\n=== {text} ===")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(path):
    """Read a list in the format of the sha256sum tool: hash, two spaces, file name."""
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            rows[name] = digest
    return rows


def env():
    return dict(os.environ, PYTHONPATH=str(REPO / "code"), SH_ROOT=str(OUT_WORK), SH_RESULTS=str(OUT_RESULTS),
                SH_DATA=str(DATA), PYTHONIOENCODING="utf-8")


def run_pipeline(*args):
    say(f"Running: python -m suarahutan {' '.join(args)}")
    subprocess.run([sys.executable, "-m", "suarahutan", *args], env=env(), cwd=REPO, check=True)


def prepare_workspace(with_predictions=False):
    """Copy the published results and embeddings to reproduced/, so that nothing published is overwritten."""
    if not OUT_RESULTS.exists():
        shutil.copytree(RESULTS, OUT_RESULTS, ignore=shutil.ignore_patterns("*.csv.xz", "predictions_*.csv"))
    emb = OUT_WORK / "emb"
    if not emb.exists():
        shutil.copytree(REPO / "artifacts" / "emb", emb)
    if with_predictions:
        cmd_unpack()
        for p in PRED.glob("predictions_*.csv"):
            target = OUT_RESULTS / "05_predictions" / p.name
            if not target.exists():
                shutil.copy2(p, target)


# ---------------------------------------------------------------------------------------------- checks


def cmd_check(_=None):
    title("Are the files intact")
    sums = read_sums(REPO / "SHA256SUMS.txt")
    bad = [name for name, digest in sums.items() if not (REPO / name).is_file() or sha256(REPO / name) != digest]
    say(f"{len(sums) - len(bad)} of {len(sums)} files match their recorded SHA-256.")
    for name in bad[:20]:
        say(f"  changed or missing: {name}")

    title("Are the Python packages the ones we used")
    from importlib import metadata
    wrong = 0
    for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, want = line.strip().split("==")
            try:
                have = metadata.version(name)
            except metadata.PackageNotFoundError:
                have = "not installed"
            if have != want:
                wrong += 1
            say(f"  {name}: {have}" + ("" if have == want else f" (we used {want})"))
    if wrong:
        say("Some versions differ. Run: pip install -r requirements.txt")

    title("Is the code the code that made the results")
    check_script_record()
    if bad:
        raise SystemExit("Some files do not match. Please download the repository again.")


def check_script_record():
    """results/INDEX.csv records the SHA-256 of the script that made each file. Compare with the code here."""
    import csv
    places = {p.name: p for folder in ("code/suarahutan", "code/tests", "precheck") for p in (REPO / folder).glob("*.py")}
    places["papermanuscript/redraw_manuscript_figures.py"] = REPO / "papermanuscript" / "redraw_manuscript_figures.py"
    places.update({name: REPO / name for name in TABLE_SCRIPTS})
    places["papermanuscript/draw_group_confusion.py"] = REPO / "papermanuscript" / "draw_group_confusion.py"
    with open(RESULTS / "INDEX.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["script"] in places and r["script_sha256"]]
    same, line_endings, later = set(), set(), set()
    for r in rows:
        data = places[r["script"]].read_bytes()
        if hashlib.sha256(data).hexdigest() == r["script_sha256"]:
            same.add(r["script"])
        elif hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == r["script_sha256"]:
            line_endings.add(r["script"])
        else:
            later.add(r["script"])
    later -= same
    say(f"{len(same)} scripts are byte-identical to the versions recorded in results/INDEX.csv.")
    if line_endings:
        say(f"Different in line endings only (Windows to Unix): {', '.join(sorted(line_endings))}.")
    if later:
        say(f"Edited after the recorded run: {', '.join(sorted(later))}. See results/README.md for what this means.")


def cmd_unpack(_=None):
    title("Restoring the prediction files")
    sums = read_sums(PRED / "SHA256SUMS_uncompressed.txt")
    for name, digest in sums.items():
        target = PRED / name
        if target.is_file() and target.stat().st_size > 0 and sha256(target) == digest:
            say(f"  {name}: already restored")
            continue
        with lzma.open(PRED / (name + ".xz")) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        if sha256(target) != digest:
            raise SystemExit(f"{name} does not match its recorded SHA-256")
        say(f"  {name}: restored, {target.stat().st_size / 1e6:.0f} MB, SHA-256 matches the original")


def script_in_workspace(name):
    """The scripts write next to themselves, so they run from a copy inside reproduced/."""
    folder = OUT / "papermanuscript"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "papermanuscript" / name, folder / name)
    return folder / name


def make_result_tables():
    """Make the files behind Table 3 and Figure 4 again in reproduced/."""
    # Figure 4 rests on predictions. If the workspace has no plain files, give it the compressed ones.
    for name in ("predictions_fsc22_clap.csv", "predictions_fsc22_cnn.csv"):
        target = OUT_RESULTS / "05_predictions" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PRED / (name + ".xz"), target.with_name(name + ".xz"))
    for script, output in TABLE_SCRIPTS.items():
        (OUT_RESULTS / output).unlink(missing_ok=True)  # the copy of the published file must not pass for a new one
        subprocess.run([sys.executable, str(REPO / script)], env=env(), cwd=REPO, check=True, stdout=subprocess.DEVNULL)


def cmd_tables(_=None):
    title("Rebuilding the tables of the paper")
    prepare_workspace()
    script = script_in_workspace("make_tables.py")
    subprocess.run([sys.executable, str(script)], env=env(), cwd=REPO, check=True, stdout=subprocess.DEVNULL)
    new = (OUT / "papermanuscript" / "tables_generated.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    old = (REPO / "papermanuscript" / "tables_generated.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    if new != old:
        raise SystemExit("The rebuilt tables differ from papermanuscript/tables_generated.md")
    say("The rebuilt tables are identical to papermanuscript/tables_generated.md.")
    make_result_tables()
    if compare_files(list(TABLE_SCRIPTS.values()), OUT_RESULTS):
        raise SystemExit("The rebuilt values of Table 3 or Figure 4 differ")


def cmd_figures(_=None):
    title("Redrawing the figures of the paper")
    prepare_workspace()
    script = script_in_workspace("redraw_manuscript_figures.py")
    subprocess.run([sys.executable, str(script)], env=env(), cwd=REPO, check=True)
    # Figure 4 has its own script, which takes its style from the script above
    (OUT_RESULTS / "figures" / "fig_group_confusion.csv").unlink(missing_ok=True)
    script = script_in_workspace("draw_group_confusion.py")
    subprocess.run([sys.executable, str(script)], env=env(), cwd=REPO, check=True)
    names = sorted(p.name for p in (RESULTS / "figures").glob("*.csv") if p.name != "fig2_change_vs_storage.csv")
    failed = compare_files(["figures/" + n for n in names], OUT_RESULTS)
    say(f"New images are in {(OUT_RESULTS / 'figures').relative_to(REPO)}. Compare them with results/figures by eye.")
    say("Without the Times New Roman font, the text looks different, but the plotted numbers do not change.")
    if failed:
        raise SystemExit("Some plotted values differ")


def cmd_numbers(args):
    title("Checking the main numbers of the paper")
    folder = Path(args.results).resolve() if getattr(args, "results", None) else RESULTS
    code = subprocess.run([sys.executable, str(REPO / "papermanuscript" / "check_paper_numbers.py"), str(folder)],
                          env=env(), cwd=REPO).returncode
    if code:
        raise SystemExit("Some numbers differ from the paper")


def cmd_quick(args):
    cmd_check()
    cmd_unpack()
    cmd_tables()
    cmd_figures()
    cmd_numbers(args)
    title("Done")
    say("The tables, the plotted values and the main numbers all match the paper.")


# ---------------------------------------------------------------------------------------------- reruns


def cmd_classifiers(_=None):
    title("Refitting the CLAP classifiers from the saved embeddings (about 15 minutes)")
    prepare_workspace(with_predictions=True)
    run_pipeline("clap-lr")
    if compare_files(CLASSIFIER_FILES, OUT_RESULTS):
        raise SystemExit("Some results differ")


def cmd_statistics(_=None):
    title("Recomputing every score, bound and verdict (about 1.5 hours on a 4-core laptop)")
    prepare_workspace(with_predictions=True)
    run_pipeline("analyse")
    run_pipeline("fragility")
    make_result_tables()
    if compare_files(STATISTICS_FILES, OUT_RESULTS):
        raise SystemExit("Some results differ")


def cmd_band_test(_=None):
    title("Repeating the band-exchange test (about 10 minutes)")
    if not (EXTRAS / "feat" / "logmel_fsc22_ref.npy").is_file():
        raise SystemExit("This test needs the extra files. Run first: python reproduce.py get-extras")
    prepare_workspace()
    for name in ("feat", "runs"):
        target = OUT_WORK / name
        if not target.exists():
            shutil.copytree(EXTRAS / name, target)
    run_pipeline("cnn-diagnostic")
    if compare_files(BAND_TEST_FILES, OUT_RESULTS):
        raise SystemExit("Some results differ")


def cmd_compare(args):
    title("Comparing with the published results")
    folder = Path(args.against).resolve() if args.against else OUT_RESULTS
    if compare_files(CLASSIFIER_FILES + STATISTICS_FILES + BAND_TEST_FILES, folder):
        raise SystemExit("Some results differ")


def compare_files(files, folder):
    """Compare CSV files with the published ones: text must match, and numbers must agree within TOLERANCE."""
    import numpy as np
    import pandas as pd
    prepare_published = any(f.startswith("05_predictions") for f in files)
    if prepare_published:
        cmd_unpack()
    failed = 0
    for rel in files:
        old, new = RESULTS / rel, Path(folder) / rel
        if not new.is_file():
            say(f"  not made yet:  {rel}")
            continue
        if not old.is_file():
            say(f"  no published copy: {rel}")
            continue
        if sha256(old) == sha256(new):
            say(f"  identical:     {rel}")
            continue
        a, b = pd.read_csv(old), pd.read_csv(new)
        notes = same_table(a, b, np, pd)
        if notes:
            failed += 1
            say(f"  DIFFERENT:     {rel} ({notes})")
        else:
            say(f"  same numbers:  {rel}")
    say(f"{failed} file(s) differ." if failed else "No differences found.")
    return failed


def same_table(a, b, np, pd):
    # Columns that record how long a run took differ on every machine
    skip = [c for c in a.columns if "second" in c.lower() or c.lower() in ("time", "date", "host")]
    a, b = a.drop(columns=skip, errors="ignore"), b.drop(columns=skip, errors="ignore")
    if list(a.columns) != list(b.columns):
        return "different columns"
    if len(a) != len(b):
        return f"{len(a)} rows against {len(b)}"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            if not np.allclose(xv, yv, rtol=0, atol=TOLERANCE, equal_nan=True):
                return f"column {c}, largest difference {np.nanmax(np.abs(xv - yv)):.3g}"
        elif not x.fillna("").astype(str).equals(y.fillna("").astype(str)):
            return f"column {c}"
    return ""


# ---------------------------------------------------------------------------------------------- downloads


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    say(f"  downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "forest-sound-encoding-reproduce"})
    with urllib.request.urlopen(request) as src, open(partial, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    partial.replace(target)


def cmd_get_extras(args):
    title("Getting the extra files from the GitHub release")
    for name, digest in read_sums(REPO / "extras_checksums.txt").items():
        archive = EXTRAS / "downloads" / name
        if not archive.is_file() or sha256(archive) != digest:
            if args.source:
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(args.source) / name, archive)
            else:
                fetch(f"{RELEASE_URL}/{name}", archive)
        if sha256(archive) != digest:
            raise SystemExit(f"{name} does not match its recorded SHA-256")
        say(f"  {name}: SHA-256 matches")
        with tarfile.open(archive) as t:
            t.extractall(EXTRAS, filter="data")
    say(f"Unpacked into {EXTRAS.relative_to(REPO)}.")


def cmd_get_data(args):
    title("Getting the source audio")
    fsc22, esc50 = DATA / "FSC22.zip", DATA / "ESC-50" / "ESC-50-master.zip"
    if not fsc22.is_file():
        if not args.source:
            raise SystemExit("FSC22 needs one manual step, because the download needs a free Kaggle account.\n"
                             f"  1. Download the zip from {FSC22_PAGE}\n"
                             f"  2. Rename it to FSC22.zip and put it in {DATA}\n"
                             "  3. Run this command again\n"
                             "See data/README.md for details.")
        shutil.copy2(Path(args.source) / "FSC22.zip", fsc22)
    if not esc50.is_file():
        fetch(ESC50_URL, esc50)
    prepare_workspace()
    run_pipeline("verify", str(fsc22), str(esc50))
    say((OUT_RESULTS / "01_meta" / "source_verify.txt").read_text(encoding="utf-8"))


def cmd_pipeline(args):
    prepare_workspace(with_predictions=args.rest[:1] in (["clap-lr"], ["analyse"], ["fragility"], ["figures"]))
    run_pipeline(*args.rest)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Check the results of the paper. Output goes to reproduced/.")
    sub = p.add_subparsers(dest="command", required=True)
    simple = [
        ("quick", cmd_quick, "about 5 minutes: check, unpack, tables, figures and numbers"),
        ("check", cmd_check, "check that files and package versions are right"),
        ("unpack", cmd_unpack, "restore the full prediction files"),
        ("tables", cmd_tables, "rebuild the tables and compare"),
        ("figures", cmd_figures, "redraw the figures and compare the plotted values"),
        ("classifiers", cmd_classifiers, "about 15 minutes: refit the CLAP classifiers from saved embeddings"),
        ("statistics", cmd_statistics, "about 1.5 hours: recompute all scores, bounds and verdicts"),
        ("band-test", cmd_band_test, "about 10 minutes: repeat the band-exchange test (needs get-extras)"),
    ]
    for name, fn, help_text in simple:
        s = sub.add_parser(name, help=help_text)
        s.set_defaults(fn=fn)
    s = sub.add_parser("numbers", help="check the main numbers of the paper against a results folder")
    s.add_argument("--results", help="folder to check (default: results/)")
    s.set_defaults(fn=cmd_numbers)
    s = sub.add_parser("compare", help="compare a rerun with the published results")
    s.add_argument("--against", help="results folder of your rerun (default: reproduced/results)")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("get-extras", help="download the large extra files from the GitHub release")
    s.add_argument("--from", dest="source", help="use a local folder that holds the archives")
    s.set_defaults(fn=cmd_get_extras)
    s = sub.add_parser("get-data", help="download ESC-50, then check every audio file of both datasets "
                                        "(FSC22 needs a manual download from Kaggle first)")
    s.add_argument("--from", dest="source", help="use a local folder that holds FSC22.zip")
    s.set_defaults(fn=cmd_get_data)
    s = sub.add_parser("pipeline", help="run any pipeline command with the paths of this repository")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_pipeline)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
