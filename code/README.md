# Pipeline code

This page is the technical reference for the pipeline. Most readers should start with the [main README](../README.md) and `reproduce.py`, which set the paths below for you. For a full rerun from raw audio, see the [full rerun guide](../docs/full_rerun_guide.md).

Package `suarahutan` implements `../docs/Compute_Workflow.md`. Run every command as `python -m suarahutan <command>` with `code/` on `PYTHONPATH`. On a pod, use `./run.sh`, which sets the paths and runs long stages inside `tmux`.

## Paths (environment variables)

| Variable | Meaning | Laptop default | Pod (`run.sh`) |
|---|---|---|---|
| `SH_ROOT` | Working folder: chunks, features, embeddings, runs, logs, audio archive | `work/` in this repository | `/workspace/suarahutan` |
| `SH_DATA` | Folder with `FSC22.zip` and `ESC-50-master.zip` (or `ESC-50/ESC-50-master.zip`) | the folder `Dataset` next to this repository | `$SH_ROOT/raw` |
| `SH_RESULTS` | Results folder | `results/` in this repository | `$SH_ROOT/results` |
| `SH_FFMPEG` | ffmpeg executable | `ffmpeg` | `$SH_ROOT/cache/ffmpeg/ffmpeg` |
| `SH_CLAP_CKPT` | CLAP checkpoint | `$SH_ROOT/cache/630k-audioset-best.pt` | same |

## Commands in order

| Stage | Command | Output |
|---|---|---|
| 0 | `manifest` | `results/01_meta/manifest.csv` (checks counts against the protocol) |
| 0 | `checksums` | `results/01_meta/source_checksums.csv`, `source_zips.txt` |
| 1 | `code/upload_fsc22.sh "<ssh target>"` (bash, on the laptop) | `raw/FSC22.zip` on the pod: 13 parts of 100 MB, resumable, joined and checked against the laptop zip's SHA-256 |
| 1 | `code/setup_pod.sh` (on the pod, once) | Python 3.11 environment, ffmpeg, CLAP checkpoint, ESC-50 zip and model caches on the volume; CLAP load test on the float input path |
| 1 | `verify <zips...>` | `results/01_meta/source_verify.txt` (pod copy against the laptop checksums) |
| 1 | `stage1` (or the steps below) | everything up to the near-duplicate list |
| 1 | `versions` | `results/01_meta/software_versions_<host>.txt` |
| 1 | `preprocess --workers N` | `work/chunks/*` and `work/audio/*`; resumable |
| 1 | `pack [--accept-qc "reason"]` | `work/feat/logmel_*.npy`; `results/02_audio/*` (QC report, lag distribution, storage, descriptors, degradation). A failed quality check exits with status 2 and writes no completion marker; `--accept-qc` continues after a person has looked, and logs the reason |
| 1 | `clap-check` | `results/01_meta/clap_check.txt`, `clap_check_clips.csv`: real CLAP on one reference clip per class and the loudest decoded clip (unit length, repeatable, batch-invariant, float input keeps audio above full scale; versions, checkpoint hash, zero-shot sanity). Exits non-zero if a check fails |
| 1 | `clap --versions ref` | `work/emb/clap_*_ref.npy` |
| 1 | `neardup` | `results/01_meta/near_dup_pairs.csv` (top CLAP pairs, plus pairs whose file names suggest one recording) |
| 2 | `listen` (on the laptop, after copying `near_dup_pairs.csv` into `results/01_meta/`) | `work/listen/index.html`: play each pair, mark copy / different / unsure, save `near_dup_decisions.csv` into `results/01_meta/` |
| 2 | `neardup-final` (on the laptop, reads the source zips) | `results/01_meta/near_dup_waveform.csv` (overlap correlation per pair), `near_dup_final.csv` and `.txt`: evidence category per pair (shared audio, suspected same session, flagged by waveform screen, different by listening, no waveform match detected) and whether it is grouped |
| 2 | `folds` | `results/01_meta/folds.csv`, `fold_summary.csv`, `leakage_splits.csv` (grouped pairs from `near_dup_final.csv` merged in FSC22; every ESC-50 fragment of a flagged source recording excluded), `folds_built_with.txt` |
| 2 | `jobs` | `results/01_meta/job_list.csv` (87 jobs) |
| 3 | `cnn-check [--device cuda]` | `results/01_meta/cnn_check_gpu.txt` (or `_cpu`): one fold stopped after epoch 1, restarted in a new process, compared with an uninterrupted run; seconds per epoch. `run.sh stage3` needs it to pass first |
| 3 | `supervise --workers N --stop-pod` | `work/runs/*`; at the end `collect` and the pod stops itself. A killed worker's job is released, counted as one failure and resumed |
| 3 | `status` | progress, running jobs, failures, estimated time left |
| 3 | `collect` | `results/04_training/*`, `results/05_predictions/*` |
| 1, 3 | `clean` | deletes log-mel chunk files once `pack` finished, and 48 kHz chunk files (about 26 GB) once all CLAP embeddings are packed |
| 4 | `clap-lr [--jobs N]` (stops if any clip lacks an embedding; `--partial` for tests only) | CLAP logistic regression for both scenarios and the ESC-50 models, and the 20-split leakage audit: `results/04_training/clap_lr_tuning.csv`, `results/05_predictions/*_clap.csv`, `results/03_audit/leakage_clap_*.csv`; resumable per unit |
| 4 | `analyse` | starts with `results/06_metrics/coverage.csv` and stops if any planned comparison is incomplete (`--partial` for tests only); then `results/06_metrics/*` (metrics, confusion, verdicts with Bonferroni bounds from 100,000 paired draws, percentiles of each bootstrap Δ, sensitivity without band-limited clips, CNN seed spread, CLAP embedding shift), `results/03_audit/shortcut_cnn_*` and `results/08_esc50/*` |
| 4 | `fragility [--boot 2000]` | `results/07_fragility/*`: class-level recall change and Spearman correlations, clip-level penalised logistic regression with properties centred within class and a recording bootstrap (every setting, both models), and a penalty check (C = 0.1 to 100, with and without centring) |
| 4 | `figures` | `results/figures/`: an early storage plot and the class-level fragility panels, each with its data CSV. The paper's final figures are drawn by `papermanuscript/redraw_manuscript_figures.py` |
| 4 | `cnn-diagnostic` (needs `work/feat/logmel_fsc22_ref` and `_sr32k`, and `work/runs/cnn_main_ref_s1_f*/weights_fp16.pt`) | `results/03_audit/cnn_band_diagnostic*`: reference against 32 kHz features per mel band, before and after each fold's normalisation, and the seed-1 reference models' scores when only the bands above 15 kHz are exchanged |
| 4 | `bootstrap-selftest` | bootstrap check on fake predictions |

Two short scripts outside the package make the files behind Table 3 and Figure 4 from saved results: `storage_decision_table.py` and `group_confusion.py`. `python reproduce.py tables` runs both.

## Stopping and resuming

Every command can be stopped and run again. Done units are skipped:
- **Preprocessing:** a chunk of 25 clips; its `measures.csv` is written last.
- **CLAP:** one chunk in one version.
- **CNN training:** a job's `done.json`. A running job saves a checkpoint at least every 3 minutes and resumes from it.

## Test

`python code/tests/stage0_test.py <work dir> --workers 4 --fresh` runs every step on 6 chunks (150 clips), with the stand-in CLAP model. It stops preprocessing and a CNN job partway on purpose, kills a worker in the middle of a job, makes one quality check fail, and runs Stage 4 on incomplete predictions, then checks that each is handled correctly. Its results go to `<work dir>/results`, never to the project's `results/`.
