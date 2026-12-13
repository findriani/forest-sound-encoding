# Results

This folder holds every result of the study, including results that the paper does not report. Scripts wrote all these files. Nobody edited them by hand.

| Folder or file | What it holds |
|---|---|
| `INDEX.csv` | One row per result file: what it is, the script that made it with the script's SHA-256, the date and where the paper uses it |
| `RESULTS_NOTES.md` | The lab notebook: what ran, when, how long it took, every decision and every change of plan |
| `00_precheck/` | Data checks made before any training, such as clips that were band-limited before upload |
| `01_meta/` | The list of clips, the data splits, near-duplicate decisions, the job list, software versions and the run log |
| `02_audio/` | File sizes per setting, recording properties per clip, how much each setting changed each clip and the audio quality checks |
| `03_audit/` | The sample-rate shortcut test, the comparison of random and recording-grouped splits, and the band-exchange test |
| `04_training/` | Learning curves of all CNN trainings and the tuning scores of the CLAP classifiers |
| `05_predictions/` | Every prediction of every model, with all class probabilities |
| `06_metrics/` | Scores, confusion matrices, bootstrap bounds and verdicts |
| `07_fragility/` | Which classes and recordings lost most, per setting |
| `08_esc50/` | Scores on the second dataset, ESC-50 |
| `figures/` | Each figure as an image, with a CSV file of the plotted values |

## Start here

The main results are in three files:

- `06_metrics/verdicts.csv` has one row per model, scenario, setting and sound group, with the change in score, its bounds and the verdict.
- `06_metrics/verdicts_combined.csv` gives the verdict for all three sound groups together.
- `02_audio/storage.csv` gives the storage that each setting needs.

Two more files give tables of the paper directly. `06_metrics/storage_decision_table.csv` (Table 3) puts storage and verdicts side by side, one row per setting. `06_metrics/group_confusion.csv` (Table 5) shows which sound group the clips of each group were assigned to.

In these files, settings have short names: `sr32k`, `sr16k` and `sr8k` are the lower sample rates, `pcm8` is 8-bit, and `mp3_64` or `opus_128` are the codecs at that bit rate. `pcm8_bestgain` is 8-bit at best-case gain, a supplementary test. `lp12k` is audio low-pass filtered at 12 kHz for the shortcut test. `code/suarahutan/config.py` defines them all.

## Compressed prediction files

The prediction files are too large for GitHub as plain CSV (up to 192 MB each), so they are stored as `.csv.xz`. This command restores them and confirms that each one is byte-identical to the original:

```bash
python reproduce.py unpack
```

`INDEX.csv` uses the names of the plain CSV files.

## Earlier versions

Some results were redone, for example when the bootstrap went from 10,000 to 100,000 resamples. The old files were kept under `_superseded/`, and `RESULTS_NOTES.md` explains each case. To save space, these files are in the GitHub release, and `python reproduce.py get-extras` places them in `extras/_superseded/`. `INDEX.csv` still lists them under their old path.

## Scripts and their recorded checksums

`python reproduce.py check` compares each script here with the SHA-256 recorded in `INDEX.csv`. Three scripts do not match byte for byte, and these are the reasons:

- `clap_embed.py` differs only in its line endings. We converted all code from Windows to Unix line endings before the code ran on the cloud machine.
- `__main__.py` was edited after its recorded runs, which made only the software-version lists.
- `code/tests/stage0_test.py` was edited after its recorded runs, which made only test reports.

Their edits do not touch any scientific result recorded in `INDEX.csv`. All other scripts match byte for byte.

## Machine names

File names such as `software_versions_1b3299541d2f.txt` and `software_versions_DESKTOP-FQ00KQG.txt` contain the name of the machine that ran the step. The first is the cloud GPU machine, and the second is the Windows laptop.
