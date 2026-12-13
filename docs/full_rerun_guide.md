# Full rerun guide

This guide repeats the whole experiment from the raw audio. Most readers do not need it. The quick check and the statistics rerun in the [main README](../README.md) run on a laptop.

## What you need

| Item | What we used |
|---|---|
| Machine | Linux with an NVIDIA GPU. We rented an RTX 3090 with 32 CPU cores from RunPod. Any provider should work |
| Disk | About 60 GB. Our run peaked at about 45 GB and kept 10 GB after clean-up |
| Time | About 3 hours of machine time, or about 1.6 hours for setup and audio and 1.3 hours for CNN training |
| Cost | About US$1.50 at US$0.50 per hour, in November 2026 |
| Audio | `FSC22.zip` and `ESC-50-master.zip`, see [`data/README.md`](../data/README.md) |

We ran these steps with the same code in November 2026. We have not repeated the GPU steps from a fresh clone of this repository.

## How close your results should be

- **Audio versions and CLAP embeddings** depend on the exact builds of ffmpeg and its codecs. We used ffmpeg n8.1.3 (`results/01_meta/software_versions_1b3299541d2f.txt`). The setup script downloads the latest 8.1 build, so MP3 and Opus files may differ slightly.
- **CNN training** on a GPU is not exactly repeatable, even with fixed seeds. Expect differences of about the spread between our three seeds, which is about 0.03 macro-F1 for the reference model.
- **Everything after the predictions** is deterministic. It gives the same output from the same predictions.

## Steps

### 1. Prepare the machine

Choose a folder with enough disk space. The scripts keep everything in it, including the Python environment and caches.

```bash
git clone https://github.com/findriani/forest-sound-encoding.git
cd forest-sound-encoding
export SH_ROOT=/workspace/suarahutan
bash code/setup_pod.sh
```

The script installs Python 3.11, PyTorch, CLAP, scikit-learn and ffmpeg, and downloads ESC-50 and the model weights. It is safe to run again. `requirements-gpu.txt` lists the versions of the main packages that we used. The version of scikit-learn matters, because other versions assign different folds.

### 2. Add FSC22 and our decisions

Download `FSC22.zip` as described in [`data/README.md`](../data/README.md) and put it in `$SH_ROOT/raw/`. We sent it from a laptop with `code/upload_fsc22.sh`. That script accepts only the exact zip that we used, so if your download is packaged differently, use `scp` or a similar tool. Then copy the pre-check results, the clip list and the frozen data splits into the working folder:

```bash
mkdir -p "$SH_ROOT/results"
cp -r results/00_precheck results/01_meta "$SH_ROOT/results/"
chmod +x code/*.sh
```

Check the audio against our checksums. The report is in `$SH_ROOT/results/01_meta/source_verify.txt` and should say `missing: 0` and `different: 0`.

```bash
code/run.sh cmd verify "$SH_ROOT/raw/FSC22.zip" "$SH_ROOT/raw/ESC-50-master.zip"
```

### 3. Make the audio versions and the reference embeddings

```bash
code/run.sh stage1
code/run.sh status
```

The first command runs inside `tmux`, so it continues if you disconnect. It makes every version of every clip, runs the quality checks and embeds the reference audio with CLAP. It can stop and resume at any time.

In our run, the quality check stopped this step. The alignment rule flagged 43 of the 29,381 clip versions, all Opus. A follow-up found no real delay (`results/02_audio/qc_shifted_followup.txt`). If you see the same result, record your reason and continue with the commands below. They finish the packing, check CLAP, make all the embeddings and delete temporary files to free about 26 GB.

```bash
code/run.sh cmd pack --accept-qc "Same Opus alignment flags as the published run; see 02_audio/qc_shifted_followup.txt"
code/run.sh cmd clap-check
code/run.sh cmd clap --versions all
code/run.sh cmd clean
```

`code/stage1_finish.sh` is the script that we used for part of this on our machine. It is kept as a record.

### 4. Near-duplicate decisions and data splits

You can skip this step and use our frozen files, which you copied in step 2. A person listened to clip pairs to make these decisions, and `results/01_meta/near_dup_decisions.csv` records them.

To repeat it, first list the similar pairs on the GPU machine with `code/run.sh cmd neardup`. Then run these commands on a machine with speakers. They write to `reproduced/results/01_meta/`, and you copy that folder's files back to the GPU machine. The listening page saves your choices as `near_dup_decisions.csv`, which belongs in the same folder.

```bash
python reproduce.py pipeline listen
python reproduce.py pipeline neardup-final
python reproduce.py pipeline folds
python reproduce.py pipeline jobs
```

### 5. Train the models

First, one check must pass. It stops a training run partway, restarts it and compares the result with an uninterrupted run.

```bash
code/run.sh cnn-check
code/run.sh stage3 4
```

The second command starts 87 jobs with 4 at once on the GPU: all CLAP embeddings and 86 CNN trainings. Our queue took 66 minutes on an RTX 3090. On RunPod, the machine stops itself at the end. Elsewhere, it prints a message and stays on. Follow the progress with `code/run.sh status`.

### 6. Classifiers, statistics and figures

These steps do not need a GPU.

```bash
code/run.sh cmd clap-lr
code/run.sh cmd analyse
code/run.sh cmd fragility
code/run.sh cmd figures
code/run.sh cmd cnn-diagnostic
```

Then make the files behind Table 3 and Figure 4:

```bash
SH_RESULTS="$SH_ROOT/results" python code/storage_decision_table.py
SH_RESULTS="$SH_ROOT/results" python code/group_confusion.py
```

### 7. Compare with our results

Copy `$SH_ROOT/results` to a machine with this repository, if needed. Then run:

```bash
python reproduce.py compare --against "$SH_ROOT/results"
python reproduce.py numbers --results "$SH_ROOT/results"
```

If you only change the seed or a setting, expect the first command to report differences. The second command shows how far the main numbers moved from the paper.

## The pre-check scripts

The folder `precheck/` holds the scripts for the data checks made before any training. Their outputs are in `results/00_precheck/`, and the pipeline reads them from there, so you do not need to run them again. These scripts ran once, by hand, with the audio folder and an output folder as arguments. `data_checks.py` and `bandwidth_audit.py` also read `fsc22_inventory.csv` and `esc50_meta.csv` from the folder in the `TEMP` environment variable. Copies of those two files are in `results/00_precheck/`.

## Test the code without a GPU

This test runs every step on 150 clips, with a stand-in for CLAP. It stops work on purpose, kills a worker and makes a quality check fail, and then checks that each case is handled correctly. It took about 21 minutes on our laptop. It needs ffmpeg and `requirements-audio.txt`, and writes only to the folder that you give it.

```bash
export SH_DATA="$PWD/data"
PYTHONPATH=code python code/tests/stage0_test.py reproduced/stage0_test --workers 4 --fresh
```

The technical reference for each command is in [`code/README.md`](../code/README.md). The design of the workflow is in [`Compute_Workflow.md`](Compute_Workflow.md).
