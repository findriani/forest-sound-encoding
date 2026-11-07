# Compute workflow: keeping GPU time short

Version 0.4, 1 November 2026 (0.2 added stop-and-resume and unattended pod runs, Section 7; 0.3 added the results folder and master notes, Section 5; 0.4 applies a colleague's review of the Stage 0 code: a CLAP check, a GPU restart check, recovery from killed workers, a quality check that stops Stage 1, and a coverage check before Stage 4). Companion to `Research_Protocol_RESTI.md`. It describes where each step runs and how data moves, so that the GPU pod is switched on only when the GPU has work to do.

---

## 1. Principles

1. **The GPU pod runs only while the GPU is busy.** Software setup, audio processing, listening checks and statistics happen before or after the GPU session, on cheaper machines.
2. **Audio is processed once, never inside the training loop.** Earlier slow runs were caused by decoding audio and computing spectrograms on the CPU in every epoch while the GPU waited. Here, every audio version is turned into finished model inputs once. Training reads those arrays straight from GPU memory: no audio decoding, no spectrogram computation and no DataLoader workers during training.
3. **Large data never crosses the home internet connection.** The only upload is FSC22.zip (1.3 GB). Large intermediate files stay on RunPod storage, and only small results are downloaded.
4. **Every step can be stopped and resumed, and pod work does not need the laptop.** Work is split into small units whose outputs are written atomically, and pod jobs run detached from the SSH connection (Section 7).
5. **No debugging on paid machines.** All code is tested end to end on the laptop with a small subset first.
6. **Everything is logged, not only what the paper needs.** All results go to one `results/` folder as CSV and TXT files with a master notes file, so later papers can use analyses and figures not planned yet (Section 5).

---

## 2. Workload: measured and estimated

**Laptop** (measured 1 November 2026): Intel i5-8265U, 4 cores, 12 GB RAM, no NVIDIA GPU, Python 3.14, ffmpeg 8.1.

**Preprocessing time, measured on the laptop** (30 random FSC22 clips, one process). Producing all 11 versions of one clip, including its 48 kHz copy for CLAP and its log-mel spectrogram, takes **1.4 s**:

| Step | ms per clip | Share |
|---|---|---|
| Read from zip, mono | 55 | 4% |
| Reference (soxr to 44.1 kHz) | 6 | 0.4% |
| 32, 16, 8 kHz (soxr down and up) | 30 | 2% |
| 8-bit with dither | 8 | 0.5% |
| MP3 at 3 bitrates (ffmpeg encode and decode) | 525 | 38% |
| Opus at 3 bitrates (ffmpeg encode and decode) | 579 | 42% |
| 48 kHz copies for CLAP | 63 | 5% |
| Log-mel spectrograms | 115 | 8% |

Twelve ffmpeg calls take 80% of the time, mostly in starting a new process for each call, which is slow on Windows. For all 2,303 clips that need every version (1,860 FSC22 and 443 ESC-50), that is about **55 minutes on one laptop core**, or about 20 minutes using all four. On a 16 to 32 vCPU Linux pod it should take a few minutes.

**Size of what preprocessing produces:**

| Output | Items | Size | Used by |
|---|---|---|---|
| Log-mel arrays (float16, 128 × 501 per clip) | 29,381 | 3.8 GB | CNN |
| 48 kHz waveforms (float32, 5 s per clip) | 27,193 | 26 GB | CLAP, temporary |
| Reduced audio files (FLAC, MP3, Opus as encoded) | about 29,000 | about 2.5 GB | Storage figures, listening, archive |
| CLAP embeddings (512 values per clip) | 27,193 | 56 MB | Logistic regression |

Counts: FSC22 main set 1,860 clips × 12 versions (reference, 10 settings, 8-bit at best-case gain); the shortcut audit's 2,024 clips at native bandwidth and low-passed at 12 kHz; ESC-50 443 clips × 11 versions.

**Decision: preprocess on RunPod, not on the laptop.** The work itself is small, but its output (about 30 GB) is too large to upload from home, the laptop has no GPU for CLAP, and `laion_clap` has not been tested on Python 3.14 under Windows. Uploading the 1.3 GB source zip and processing next to the GPU avoids all three problems.

**GPU time (estimate, to be replaced by the smoke-test measurement in Stage 3).**
- CNN: 86 trainings. Each covers about 1,200 training clips × 60 epochs at batch 32 (about 2,200 steps) on ResNet-18 with 128 × 501 inputs, roughly 1 minute on an RTX 4090 when the data sit in GPU memory. That is about 1.5 hours one at a time, or about 45 to 60 minutes with 3 or 4 trainings sharing the GPU.
- CLAP: 27,193 clips, one forward pass each, about 5 to 10 minutes.
- **Total: about 1 to 2 GPU-hours**, against the 7 to 12 hours assumed in the protocol.

---

## 3. Stages

| Stage | Where | Work | Wall time | GPU billed |
|---|---|---|---|---|
| 0 | Laptop | Write code; test every step on a 20-clip subset | 1 to 2 days | No |
| 1 | RunPod CPU pod + network volume | Software setup, data upload, preprocessing, quality checks, CLAP on reference audio, near-duplicate list | 1 to 2 hours | No |
| 2 | Laptop | Listen to near-duplicate pairs; freeze folds | 1 to 2 hours | No |
| 3 | RunPod GPU pod (same volume) | Smoke test; all CNN trainings and CLAP embeddings in one queue; pod stops itself | about 1 to 2 hours | Yes |
| 4 | Laptop | CLAP classifiers, leakage audit, bootstrap, verdicts, fragility, figures | 1 day | No |

### Stage 0. Laptop: code and tests

- Write one package with these parts: manifest, preprocessing, folds, CNN runner, CLAP embedding and analysis. The code must run unchanged on Windows and Linux (use `pathlib` and call ffmpeg as a subprocess).
- Build the **manifest** from the pre-check outputs. It has one row per clip: dataset, file, class, group, recording ID, native rate, downmix rule (12 clips use the louder channel), band flag, and the ESC-50 exclusions.
- Run the whole chain on 20 clips: all versions, quality checks, 2 epochs of one CNN fold on CPU, and the bootstrap applied to fake predictions. CLAP is tested on the CPU pod in Stage 1 instead.
- Record SHA-256 checksums of `FSC22.zip` and `ESC-50-master.zip`, and of every audio file inside them, so copies obtained on the pod can be checked file by file.
- Test stopping and resuming on the laptop: interrupt the subset run partway and run it again.

### Stage 1. RunPod CPU pod: setup and preprocessing

1. **Network volume** (about 60 GB) in a data center that offers both CPU pods and RTX 4090 GPUs. Everything is written to the volume; nothing important stays on a pod's own disk.
2. **Software on the volume.** Use `uv` to create a Python and a virtual environment on the volume, including the CUDA build of PyTorch, `laion_clap`, `soxr` and a pinned static ffmpeg 8.1 build. Download the CLAP checkpoint, its text-encoder files and the ImageNet ResNet-18 weights into caches on the volume. Because the GPU pod mounts the same volume, it starts with all software and weights ready and spends no time installing. Write every version (ffmpeg, libmp3lame, libopus, Python packages) to `meta/versions.txt`.
3. **Data.** ESC-50 is downloaded from GitHub on the pod. FSC22 is uploaded from the laptop with `code/upload_fsc22.sh`: 13 parts of 100 MB, each skipped if already on the pod, then joined and checked against the laptop zip's SHA-256. (No Kaggle copy of FSC22 could be confirmed on 1 November 2026, and the upload needs no token.) Every audio file is then checked against the laptop's per-file checksums with `verify`.
4. **Preprocess with all CPU cores**, inside `tmux` (one worker process per core, one chunk of 25 clips at a time):
   - reference audio (mono, soxr VHQ to 44.1 kHz, 16-bit, 5 s);
   - the 10 settings plus 8-bit at best-case gain. MP3 and Opus are encoded to real files, so that ffmpeg writes the gapless delay information, then decoded to float32 and trimmed or padded to exactly 5 s;
   - the audit versions (2,024 clips at native bandwidth and low-passed at 12 kHz);
   - for each clip and version: the log-mel spectrogram and the 48 kHz CLAP waveform, saved per chunk, plus the encoded audio file kept in the archive. A final pack step joins the log-mel chunks into one array per dataset and version, in manifest order;
   - storage measurements: FLAC size of the reference, nominal sizes for the rest;
   - the fragility descriptors (high-frequency share, recorded level) recomputed on the final reference audio;
   - per-clip degradation measures for every setting against the reference: signal-to-distortion ratio, log-spectral distance, and the energy removed above the setting's cutoff. These are logged for later analysis.
5. **Quality checks**, which must pass before the GPU is rented. A failed check stops Stage 1 before CLAP, with no completion marker; `pack --accept-qc "reason"` continues only after a person has looked at the failure, and the reason is logged.
   - every array has the expected shape and contains no NaN or Inf values;
   - every decoded MP3 and Opus clip is aligned with its reference: a lag of at most 2 samples (45 µs; Opus 32 kbps shifts most clips by 1 to 2 samples, which is not corrected), or a periodic sound whose correlation peaks at another lag with almost the same value. The lag distribution is saved (`02_audio/qc_lag_distribution.csv`), and any genuinely shifted clip is listed separately for investigation;
   - every clip is exactly 220,500 samples long;
   - the 32, 16 and 8 kHz versions have no energy above their Nyquist frequency;
   - the 8-bit noise sits near −48 dBFS;
   - one sheet of spectrograms shows the same clip in all 12 versions, to check by eye.
6. **CLAP check, then CLAP on reference audio only** (2,303 clips, a few minutes on CPU).
   - The check runs the real model on one reference clip per class and on the decoded clip that exceeds full scale the most. Embeddings must be finite, of unit length, repeatable, and the same alone or in a batch. Audio above full scale must reach the model: the package's default path rounds audio to 16-bit integers and clips it, so the code passes floating-point tensors instead. The package versions, the checkpoint's SHA-256 and a zero-shot sanity score are recorded. Stage 1 stops if the check fails.
   - From the reference embeddings, list the 100 most similar clip pairs from different recordings, plus any pair at 0.98 or above, as `near_dup_pairs.csv`. Pairs whose file names suggest one recording (clips without a Freesound ID sharing a long number, such as the TreeFalling pair `tree-felli_07058029` and `felli_07058029`) are added whatever their similarity.
7. **Dry run** of the GPU job runner on CPU: one tiny job (64 clips, 2 epochs) through the same code path that Stage 3 will use. It is stopped once partway and restarted, to confirm that it resumes and finishes with the same outputs.

### Stage 2. Laptop: near-duplicate listening and folds

- Download `near_dup_pairs.csv` (a few kB). Build a local listening page from the laptop's own copy of the zips, so no audio has to be downloaded.
- A person marks which pairs are confirmed copies. Then merge their recording groups, drop ESC-50 clips that copy FSC22 clips, and create the folds: the main 24-class folds, the 26-class audit folds, the inner validation folds and the 20 leakage-audit splits. Upload `folds.csv` (a few kB).
- As carried out (1 November 2026):
  - Listening covered 17 pairs (about 15 minutes, not an hour), and `neardup-final` screened all 100 pairs by waveform.
  - 21 pairs are kept for precautionary grouping or exclusion, each with its evidence category. ESC-50 exclusion is by whole source recording (protocol Section 5.1).
- Preprocessing does not depend on this step, so nothing has to be recomputed.

### Stage 3. RunPod GPU pod: one session, one queue

1. Start an on-demand GPU pod (1 × RTX 4090, at least 8 vCPU and 32 GB RAM) on the same volume. Activate the environment from the volume.
2. **Smoke test (about 5 minutes).** First, `./run.sh cnn-check`: one CNN fold is stopped after epoch 1, restarted from its checkpoint in a new process on the GPU, and compared with an uninterrupted run. `./run.sh stage3` refuses to start until this check has passed. Then run one CNN fold for 3 epochs with 1, 2, 4 and 6 trainings sharing the GPU. Keep the setting that finishes the most trainings per hour. Also check whether `torch.compile` speeds it up, and keep it only if it does.
3. **Queue.** One job list holds every GPU task:
   - 1 CLAP job for all versions;
   - 15 CNN reference jobs (5 folds × 3 seeds);
   - 50 Scenario B jobs;
   - 10 shortcut-audit jobs;
   - 11 final models for ESC-50.

   The final models run last, because their epoch count is the median best epoch from the corresponding cross-validation jobs.
4. **Workers.** `./run.sh stage3` starts a supervisor inside `tmux`. The supervisor runs the chosen number of CNN workers plus one CLAP worker. Each worker takes the next free job and writes its outputs and a `done` marker to the volume. Stopping and resuming work as described in Section 7.
5. **Monitoring.** Check `./run.sh status` and `nvidia-smi`. GPU utilisation should stay above about 90%. The laptop can be closed at any point after the start.
6. **End.** When the queue is empty, the supervisor writes a summary and stops the pod itself with `runpodctl stop pod $RUNPOD_POD_ID` (check the exact command on the pod during Stage 1). It also stops the pod in the other cases in Section 7.2. So a run that finishes or hangs at night does not keep billing.
7. **Collect and download.** A collect step converts the job outputs into CSV files under `results/`: every prediction with all class probabilities, learning curves and the job summary. Download `results/` (about 200 MB) and the CLAP embeddings (56 MB, into `artifacts/`). The model weights (about 2 GB) stay on the volume, and can be downloaded later if a future paper needs them.

### Stage 4. Laptop: everything that needs no GPU

Logistic regression on the CLAP embeddings for all folds, scenarios and settings, including C selection with grouped cross-validation; the leakage audit's 20 splits; the ESC-50 models; the paired recording bootstrap (100,000 resamples since the Stage 4 review, vectorised); the verdicts; the fragility models (2,000 bootstraps); and all figures. All of these are small (at most 1,860 × 512 inputs) and take minutes on the laptop. Every output goes to `results/`, and `RESULTS_NOTES.md` is updated (Section 5).

---

## 4. Layout on the network volume

```
/workspace/suarahutan/
  raw/        FSC22 and ESC-50 source files, per-file checksums
  env/        uv Python and virtual environment
  cache/      CLAP checkpoint, text-encoder files, ResNet-18 weights, ffmpeg binary
  meta/       manifest.csv, folds.csv, versions.txt, storage.csv, descriptors.csv
  audio/      <dataset>/<version>/ encoded files (archive and storage figures)
  chunks/     <set>_<chunk>.* log-mel and 48 kHz arrays for 25 clips, all versions, plus measures
  feat/       logmel_<dataset>_<version>.npy   float16 [clips, 128, 501], packed from chunks
  emb/        chunks/<chunk>__<version>.npy, then clap_<dataset>_<version>.npy   float32 [clips, 512]
  runs/       <job_id>/ state marker, log.csv, checkpoint.pt (only while running),
              logits.npz, best_epoch.txt, weights_fp16.pt
  logs/       supervisor and worker logs, status.json
  results/    same structure as the laptop's results folder (Section 5); copied to the laptop after each stage
```

Every packed array follows manifest row order. Exclusions and folds are applied by index, so the arrays never change after Stage 1. Log-mel chunk files are deleted after packing is verified, and 48 kHz chunk files after the CLAP embeddings are complete.

---

## 5. Results folder and master notes

All results are kept, not only those planned for the RESTI paper. The folder is a master record for this paper and later ones, so analyses and figures not thought of yet can be made later without rerunning anything. Logging a result does not mean reporting it.

**Where.** `PKDN2025-part3/results/` on the laptop is the master copy. Pod stages write the same structure to `/workspace/suarahutan/results/`, and the laptop copy is updated after each stage.

**Formats.**
- **CSV for every table.** UTF-8, a header row, one row per observation, long format where practical, full numeric precision, and an empty cell for missing values.
- **TXT** for logs, software versions and free-form reports.
- **PNG (300 dpi)** for figures, always with a CSV of exactly the plotted values beside it.
- **Markdown** only for the master notes, `RESULTS_NOTES.md`.
- **Exceptions.** Arrays that are impractical as CSV (CLAP embeddings, model weights, spectrograms) are kept as binary files in `artifacts/`, next to `results/`, and listed in the index.

**Folder map.**

```
results/
  RESULTS_NOTES.md   master notes (below)
  INDEX.csv          one row per file: path, description, rows, producing script and its SHA-256, date, stage, used_in
  00_precheck/       pre-experiment data checks (31 October 2026)
  01_meta/           manifest, settings, folds, near-duplicate decisions, software versions, run log, job list, timings
  02_audio/          storage per setting and per clip, recording descriptors, per-clip degradation measures, quality checks
  03_audit/          sample-rate shortcut (rule and CNN), leakage audit per split
  04_training/       learning curves of every CNN job, job summary (best epoch, time, GPU), CLAP classifier tuning scores
  05_predictions/    every out-of-fold and final prediction with all class probabilities
  06_metrics/        overall, group and per-class metrics, confusion matrices, bootstrap replicates, verdicts, seed spread, sensitivity
  07_fragility/      class-level and clip-level fragility data and models, 8-bit at best-case gain
  08_esc50/          external check metrics
  figures/           every figure, each with its data CSV
  _superseded/       earlier versions of any result that was redone, by date
```

**Logged beyond what the RESTI paper needs.** These are cheap to store now and expensive to recreate later:
- **Every prediction.** All 24 class probabilities (26 for the audit) for every clip, model, scenario, seed, fold, training version and test version, about 150,000 rows. Any metric, calibration measure or error analysis can then be computed later.
- **Every metric for every setting**, not only group macro-F1:
  - 24-class macro-F1 and accuracy;
  - per-class precision, recall and F1;
  - confusion matrices.
- **Bootstrap percentiles** of Δ (0.05 to 99.95) for each family, setting and group. With 100,000 draws all replicates would take about 1.4 GB, so they are not kept; every draw can be regenerated from the fixed seed with `analyse`. The 10,000 replicates of the first run are in `results/_superseded/2026-11-01/`.
- **Per-clip degradation measures** for each setting: signal-to-distortion ratio, log-spectral distance and the energy removed above the cutoff.
- **Per-clip CLAP embedding shift**: the cosine similarity between each version and the reference.
- **Training records**: full CNN learning curves, best epochs, run times and GPU type for every job, and the CLAP classifier tuning scores for every C value and fold.
- **The compute log**: what ran, where, when and for how long.

**Rules.**
- **Scripts only.** Results are written by scripts, never edited by hand. `INDEX.csv` records which script made each file, with the script's SHA-256.
- **No silent overwrites.** If a finished result is redone, the old file moves to `_superseded/<date>/`, and the notes say why.
- **Usage is recorded separately.** The `used_in` column of the index and the usage map in the notes record which paper uses which file.

**`RESULTS_NOTES.md`** is updated at the end of every stage and has fixed sections:
1. How to use this folder
2. Run log: dated entries for what ran, where, wall time and GPU-hours
3. Decisions and deviations from the protocol, dated
4. Results by topic: key numbers, the files behind them, observations
5. Observations and ideas for later papers
6. Paper usage map: which file feeds which table or figure, in which paper

---

## 6. Training-loop design (what makes the GPU the bottleneck)

- **Data resident on the GPU.** A worker loads the log-mel arrays it needs (about 240 MB per FSC22 version in float16) into GPU memory once and keeps recently used versions there. Batches are drawn by indexing with a shuffled index tensor, so the CPU is idle during training.
- **Normalisation on the GPU.** Per-band mean and standard deviation are computed from the training clips of each fold.
- **Mixed precision** (bf16 autocast) and channels-last memory format.
- **Fixed implementation details** (decided now, before caching):
  - log-mel: 2,048-point (46 ms) Hann window, 441-sample (10 ms) hop, 128 mel bands from 0 to 22,050 Hz, natural log with a small floor;
  - ImageNet start: the first convolution's weights are summed over the three colour channels, which is equivalent to feeding the spectrogram three times;
  - early stopping by checkpoint selection: train all 60 epochs, evaluate the validation split after each, and keep the epoch with the highest validation macro-F1 (earliest on ties). The cost is the same as a 60-epoch cap, and the full learning curve is logged.
- **Inference in the same job.** After training, the job predicts every test version it needs. For example, a reference model predicts all 12 FSC22 versions of its test fold and, for the audit, the 12 kHz low-passed clips. No model has to be reloaded later.
- **Weights kept** (float16, about 22 MB each, about 2 GB in total) on the volume, so extra tests requested by reviewers need no retraining.

---

## 7. Stopping, resuming and running with the laptop closed

### 7.1 Every long step resumes where it stopped

Running the same command again continues the work. Nothing has to be cleaned up first.

| Step | Unit of work | Lost by a stop, at most |
|---|---|---|
| Stage 1 preprocessing | A chunk of 25 clips, all versions | The chunks in progress (under a minute each on the pod) |
| CLAP embeddings | One chunk (25 clips) in one version | The unit in progress (seconds) |
| CNN training | One training job, checkpointed during training | About 3 minutes per running job |
| Upload of FSC22.zip | A 100 MB part | The part in progress |
| Stage 4 analysis | One comparison family, audit split or bootstrap set | The unit in progress |

How this works:
- **Outputs are atomic.** Each unit writes to a temporary file and renames it only when complete. A unit counts as done only when its final file exists, so a stop can never leave a half-written file that looks finished.
- **A restart gives the same result.** Random parts are seeded per unit: the 8-bit dither per clip and version, and the CNN by job and seed. Redoing a unit therefore produces the same output.
- **CNN checkpoints.** At the end of an epoch, if at least 3 minutes have passed since the last save, the job saves to the volume:
  - the model and optimiser;
  - the random-number states;
  - the epoch number, the best-so-far weights and the validation history.

  Each save is about 180 MB. A restarted job continues from that epoch, and its result matches an uninterrupted run apart from normal GPU nondeterminism. Jobs of about 1 minute never reach a checkpoint, so the rule only costs time if the GPU turns out slower than expected. When the job finishes, the checkpoint is deleted and only the best weights are kept.
- **Queue state lives on the volume.** Marker files under `runs/<job_id>/` show whether each job is pending, running, done or failed. When the supervisor starts, it resets jobs marked running to pending, because their workers stopped with the pod. Only one pod runs the queue at a time.
- **Failures do not stall the queue.** The supervisor restarts a crashed worker. A worker that is killed (for example by the out-of-memory killer) never reaches its own clean-up and would leave its job marked running for ever. So before restarting it, the supervisor releases any job that worker still holds and records one failure for that job. The job then resumes from its checkpoint. A job that fails twice is marked failed, its error log is kept, and the other jobs continue.

### 7.2 Pod work does not need the laptop

- **Detached from SSH.** Every long command on a pod runs inside `tmux` (installed in Stage 1 if missing), never directly in the SSH session, and writes its output to log files on the volume. Closing the laptop or losing Wi-Fi only drops the SSH connection; the work continues.
- **One command per stage.** `./run.sh stage1` and `./run.sh stage3` start or resume a stage.
- **Status from any device.** `./run.sh status` prints jobs done and remaining, running jobs, failures and an estimated finish time. It works from the RunPod web terminal on any device, including a phone.
- **On-demand GPU pod, not spot.** RunPod can reclaim a spot (interruptible) pod at any time, and with the laptop closed nobody would restart it. If a pod does stop, start it again and run the same command.
- **The pod stops itself** in three cases:
  - the queue is finished;
  - only failed jobs remain;
  - no job has finished for 30 minutes.

  So a finished or hung run cannot keep billing overnight.
- **Getting FSC22 onto the volume.** The zip is uploaded in 100 MB parts, each skipped if already present, then joined and checked. This needs the laptop awake only until the upload finishes, and a broken upload resumes from the last part.
- **What still needs the laptop:**
  - Stage 0;
  - the FSC22 upload;
  - Stage 2 listening;
  - Stage 4 analysis, which pauses while the laptop sleeps and continues when it wakes;
  - downloading results, which wait safely on the volume.

---

## 8. Checks before switching on the GPU (go or no-go)

- [ ] Stage 0 subset run passes end to end on the laptop
- [ ] Quality-check report from Stage 1 passes (Stage 1 stops otherwise); spectrogram sheet looks right
- [ ] `versions.txt` written; the CLAP check passes with the real model (`01_meta/clap_check.txt`: versions, checkpoint hash, floating-point input; protocol open item 3)
- [ ] Near-duplicate decisions made, including the TreeFalling file-name pair; `folds.csv` on the volume
- [ ] Dry run of the job runner passes on the CPU pod, including the stop-and-resume test and a worker killed mid-job
- [ ] `./run.sh status` works from the RunPod web terminal, and the self-stop command works on the pod
- [ ] Job list has 87 entries (86 CNN + 1 CLAP)
- [ ] On the GPU pod, before the queue: `./run.sh cnn-check` passes (restart from a checkpoint on CUDA)

After the GPU session, Stage 4 starts with a coverage check: every planned comparison must have exactly one prediction for every clip it covers (`06_metrics/coverage.csv`). The analysis stops if any is incomplete.
