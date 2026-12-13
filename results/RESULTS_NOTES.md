# Results notes: master record

This is the lab notebook of the study, kept as the work happened from 1 November 2026 (protocol: `../docs/Research_Protocol_RESTI.md`). It keeps every result, including results that the paper does not report.

**About this public copy.** Four things differ from the private notebook. Entries about drafting the manuscript and planning its submission were removed; no experiment entry was removed. Ideas for later papers were removed. Review notes from colleagues stay private, so they are mentioned here but not included. Cloud machine IDs were replaced by `pod-1` and `pod-2`. Folder names also differ in places: `work/pod_stage3/` is now `../logs/`, and `work/emb/` is now `../artifacts/emb/`.

---

## 1. How to use this folder

- **`INDEX.csv`** lists every result file with its description, row count, producing script (with SHA-256), date, stage and the paper that uses it.
- **Formats:** CSV for tables, TXT for logs and reports, PNG figures each with a CSV of the plotted values, and this file. Binary arrays (embeddings, model weights, spectrograms) are kept in `../artifacts/`, not here.
- **Rules:** results are written only by scripts. A redone result moves the old file to `_superseded/<date>/` and gets a note in Section 3. Being listed here does not mean being reported in the paper; `../docs/paper_to_files.md` records what the paper uses.
- **Folders:**
  - `00_precheck/`: pre-experiment checks
  - `01_meta/`: manifest, settings, folds, versions, run log, timings
  - `02_audio/`: storage, descriptors, degradation, quality checks
  - `03_audit/`
  - `04_training/`
  - `05_predictions/`
  - `06_metrics/`
  - `07_fragility/`
  - `08_esc50/`
  - `figures/`

  Details are in `../docs/Compute_Workflow.md`, Section 5.
- **Scripts:** pre-check scripts are in `../precheck/`. The experiment pipeline is the `suarahutan` package in `../code/` (see `../code/README.md`). The pre-check scripts originally read `fsc22_inventory.csv` and `esc50_meta.csv` from the temporary folder; copies are now in `00_precheck/`.

---

## 2. Run log

| Date | Stage | What ran | Where | Wall time | GPU-hours |
|---|---|---|---|---|---|
| 31 Oct 2026 | Pre-check | Inventory, band-limiting detector and frozen rule, data checks, spectrum sheets | Laptop | not recorded | 0 |
| 1 Nov 2026 | Pre-check | Sample-rate shortcut tables recomputed as CSV; preprocessing timing benchmark (30 clips) | Laptop | about 2 minutes | 0 |
| 1 Nov 2026 | Stage 0 | Manifest built from the pre-check outputs (counts match the protocol); SHA-256 of all 4,025 source WAV files | Laptop | about 2 minutes | 0 |
| 1 Nov 2026 | Stage 0 | End-to-end test on 150 clips. The first run found 5 problems, all fixed; the second run passed all 9 checks (report now in `_superseded/2026-11-01/`). Review summary: a private review note | Laptop | 18 minutes | 0 |
| 1 Nov 2026 | Stage 1 | RunPod pod `pod-1` (RTX 3090, 32 vCPU, EU-CZ-1). Setup on the volume; FSC22 uploaded in 13 parts (11 minutes) and every source WAV verified (`01_meta/source_verify.txt`); pod dry run passed all 15 checks, including the real CLAP model and a restart on CUDA (`01_meta/stage0_test_report_pod.txt`). | Pod | about 40 minutes | about 0.7 (RTX 3090) |
| 1 Nov 2026 | Stage 1 | Preprocessing of all 2,467 clips (29,381 clip-versions, 100 chunks, 32 workers). The first attempt stopped at 97 chunks when the volume quota (about 45 GB) was reached; space was freed and the run resumed. CLAP check, CLAP embeddings for all versions (moved here from Stage 3), packing, quality checks (alignment rule failed for 43 Opus clip-versions; investigated and accepted, Section 3), near-duplicate list. | Pod | about 25 minutes of processing | about 0.4 (RTX 3090) |
| 1 Nov 2026 | Stage 0 | Colleague's code review: 5 problems found and fixed (Section 3). The test was rerun from scratch with 5 new checks (forced QC failure, CLAP check, worker killed mid-job, coverage stop, full-precision probabilities): all 14 passed (`01_meta/stage0_test_report_laptop.txt`). Response: a private review note | Laptop | 21 minutes | 0 |
| 1 Nov 2026 | Stage 2 | 17 near-duplicate pairs heard; waveform screen of all 100 pairs (`neardup-final`); 21 pairs kept for grouping or exclusion; folds and job list (87 jobs) built | Laptop | about 15 minutes of listening, 1 minute of computing | 0 |
| 1 Nov 2026 | Stage 2 | Colleague's review of the near-duplicate step (a private review note). Changes: evidence categories in place of "copies"; ESC-50 exclusion by source recording (433 clips, 337 full band). Freesound metadata looked up for 8 IDs. Folds and jobs rebuilt; the FSC22 folds and job list are unchanged. Response: a private review note | Laptop | about 5 minutes | 0 |
| 1 Nov 2026 | Stage 3 | Pod `pod-2` (RTX 3090). Code and Stage 2 files uploaded (checksums match); GPU restart check passed; throughput test of 1, 2, 4 and 6 trainings at once; queue of 87 jobs run with 4 workers: all finished, none failed; results collected, then the pod stopped itself (Section 4.9) | Pod | queue 66 minutes; pod about 1.3 hours | about 1.3 (RTX 3090) |
| 1 Nov 2026 | Stage 3 | Download through a CPU pod on the same volume: new results files, CLAP embeddings of all versions (`work/emb`), supervisor and worker logs and each job's `done.json` and `log.csv` (`work/pod_stage3`). 1,407 files, all matching the pod's SHA-256. Prediction counts checked against the job list (Section 4.9) | CPU pod and laptop | about 15 minutes | 0 |
| 1 Nov 2026 | Stage 4 | `clap-lr`: CLAP logistic regression for 11 training versions × 5 folds, the 11 ESC-50 final models and the 20 leakage-audit splits; prediction counts complete (FSC22 245,520 rows, ESC-50 52,393). C was chosen at the lowest grid value (0.001) in 30 of 55 units, so the grid may cut off the best C; `analyse` held back until this is decided (Section 4.3) | Laptop | 11 minutes | 0 |
| 1 Nov 2026 | Stage 4 | `clap-lr` rerun with C from 0.00001 to 100 (amendment). The same C was chosen in all 55 units; predictions and leakage-audit files are byte-identical to the first run (Section 4.3) | Laptop | 13 minutes | 0 |
| 1 Nov 2026 | Stage 4 | `versions` (laptop: `01_meta/software_versions_DESKTOP-FQ00KQG.txt`) and `analyse`: coverage check (111 of 111 comparisons complete), metrics, confusion matrices, 10,000-draw paired bootstrap and verdicts, sensitivity without band-limited clips, CNN seed spread, shortcut audit, ESC-50 and CLAP embedding shift (Sections 4.3, 4.4, 4.7, 4.8) | Laptop | 4 minutes | 0 |
| 1 Nov 2026 | Stage 4 | `fragility` (class-level correlations, clip-level models with 2,000-draw recording bootstrap, penalty check; Sections 4.5, 4.6) and `figures` (Figures 2 and 3, each with its data CSV). Review summary: a private review note | Laptop | 59 minutes and 10 seconds | 0 |
| 1 Nov 2026 | Stage 4 review | CPU pod restarted to download the reference and 32 kHz FSC22 features and the five seed-1 reference CNN models (9 files, SHA-256 checked, `logs/pod/diagnostic_download_sha256.txt`); `cnn-diagnostic` on the laptop (Section 4.4) | CPU pod and laptop | download 5 minutes, diagnostic 9 minutes | 0 |
| 1 Nov 2026 | Stage 4 review | `analyse` rerun with 100,000 bootstrap draws (was 10,000) and the new combined-verdict labels; the 10,000-draw verdict tables and replicates moved to `_superseded/2026-11-01/06_metrics/`. 2 of 168 verdicts changed (Section 4.4). The review notes are private | Laptop | 27 minutes (alongside the diagnostic) | 0 |

---

## 3. Decisions and deviations from the protocol

| Date | Decision | Where recorded |
|---|---|---|
| 31 Oct 2026 | FSC22 regrouped into animal, environmental and human activity. Axe and WoodChop merged as Chop (27 recordings were split between the two labels). Handsaw and Chainsaw removed (sample-rate shortcut). 14 clips stored below 44.1 kHz and 1 exact duplicate removed. | Protocol 5.1 |
| 31 Oct 2026 | ESC-50 external check: 13 matching classes, crickets matched to Insect, 77 clips from recordings shared with FSC22 removed | Protocol 5.8 |
| 31 Oct 2026 | Band-limiting rule frozen before any training. Band-limited clips are kept and flagged, with a sensitivity analysis without them. | Protocol 5.1 |
| 1 Nov 2026 | Fixed before any spectrogram is cached: CNN log-mel window of 46 ms; the CNN keeps the best-validation epoch of 60 (checkpoint selection) | Protocol 5.4 |
| 1 Nov 2026 | Compute workflow adopted: preprocess once on a CPU pod, one GPU session, every step resumable, all results logged here | `../docs/Compute_Workflow.md` |
| 1 Nov 2026 | Recording groups for the 17 clips without a Freesound ID follow the pre-check rule: lower-case file stem with a trailing "-n" or " (n)" removed. This gives the protocol's 1,290 recordings; a plain stem would give 1,293. | `../code/suarahutan/manifest.py` |
| 1 Nov 2026 | Implementation details fixed in code before any feature is made. They are listed below this table. | `../code/suarahutan/` |
| 1 Nov 2026 | Stage 1 ran on a GPU pod (RTX 3090, 32 vCPU), so the CLAP embeddings for all versions were made there, not in Stage 3. This also freed 26 GB of 48 kHz chunk files before packing, which the volume quota required. The Stage 3 CLAP job now finds them packed and skips. | `../code/stage1_finish.sh`, `../code/suarahutan/runner.py` |
| 1 Nov 2026 | Quality checks: the alignment rule failed for 43 of 29,381 clip-versions, all Opus. A follow-up found no genuine delay, and the checks were accepted with that reason (recorded in the run log and `feat/packed.json`). Details below the table. | `02_audio/qc_shifted_followup.csv` |
| 1 Nov 2026 | Near-duplicate check amended before any classifier was trained (the lead author's decision after hearing 15 pairs). Listening stopped after 17 pairs, and a waveform screen covers all 100. Seven pairs showed strong aligned waveform agreement, three were judged possible session relationships by listening, and eleven additional pairs were flagged by a permissive waveform rule. All 21 relationships are kept for precautionary grouping or exclusion. After the colleague's review: evidence categories are recorded, and ESC-50 exclusion is by source recording. | Protocol change list and 5.1; `01_meta/near_dup_final.txt`; `../code/suarahutan/neardup_final.py`; a private review note |
| 1 Nov 2026 | Changes from a colleague's review of the Stage 0 code, made before any feature exists. They are listed below this table. | Protocol change list, 5.1, 5.4, 5.7; `../docs/Compute_Workflow.md` v0.4; a private review note |
| 1 Nov 2026 | CLAP regularisation grid extended from 0.001-100 to 0.00001-100 (the lead author's decision), after the first `clap-lr` run chose the lowest value in 30 of 55 units, and before any metric or verdict was computed. The whole CLAP step was rerun; the first run's files are in `_superseded/2026-11-01/` and its work units in `work/clap_lr_first_grid/`. Outcome: the same C in all 55 units and identical prediction and audit files. |
| 1 Nov 2026 | Bootstrap draws raised from 10,000 to 100,000 for all verdicts (numerical refinement after the colleague's Stage 4 review: one bound lay within 0.001 of the margin and its verdict depended on the number of draws). All 100,000 replicates would take about 1.4 GB, so `06_metrics/bootstrap_delta_quantiles.csv` keeps percentiles of Δ instead; every draw can be regenerated from the fixed seed. Combined verdicts now read "acceptable for all three groups", "too much loss in at least one group" or "acceptance not established for all groups". | Protocol change list and 5.6; `../code/suarahutan/config.py`, `analysis.py`; Section 4.4 | Protocol change list and 5.4; `../code/suarahutan/clap_lr.py`; Section 4.3 |

**Implementation details fixed in code (Stage 0, 1 November 2026):**
- **Reference audio:** soxr "VHQ" resampling to 44.1 kHz, then rounding to 16 bits without dither.
- **Sample-rate settings:** each lower-rate version is also rounded to 16 bits at its own rate before being resampled back to 44.1 kHz.
- **8-bit:** TPDF dither, with the random numbers seeded by clip and setting.
- **8-bit at best-case gain:** the clip is scaled so its peak reaches full scale, quantised, then scaled back.
- **MP3:** libmp3lame at constant bitrate with otherwise default settings. Each clip is encoded to a real file, so ffmpeg writes the gapless information, and decoded to float32 by ffmpeg's own MP3 decoder.
- **Opus:** the reference is resampled with soxr to 48 kHz (float), encoded with libopus (constant bitrate, `-application audio`), decoded with libopus, and resampled with soxr back to 44.1 kHz.
- **Audit low-pass:** a 2,047-tap Kaiser-window FIR filter (β = 10) at 12 kHz, applied with zero phase.
- **Storage baseline:** FLAC at compression level 5.
- **CNN input:** log-mel with a 2,048-point Hann window, 441-sample hop and 128 Slaney mel bands from 0 to 22,050 Hz. The value stored is the natural log of mel power plus 1e-10, as float16.
- **Normalisation:** per mel band, using the training clips of each fold.
- **CNN model:** the ImageNet first-layer weights are summed over the colour channels. Training uses bf16 autocast on the GPU. A final batch of a single clip is merged into the batch before it.
- **CLAP:** the package's default handling of 5 s clips (repeat padding to 10 s). Audio is passed as float32 tensors (`use_tensor=True`), without the package's int16 round trip. The first version of the code passed NumPy arrays, which the package rounds to int16 and clips at ±1; the review found this before any embedding was made.
- **Folds:** the inner validation split for outer fold k uses seed 43 + k. The leakage-audit splits use seeds 0 to 9.
- **Bootstrap:** seed 20261101. The same recording draws are used for every comparison.
- **Spectral measures:** the high-frequency shares and the energy above each cutoff use Welch spectra (Hann window, 4,096-sample segments), as in the pre-check. In the first laptop test, an unwindowed whole-clip FFT reported false energy above the cutoff, up to −25 dB, because many clips start at a non-zero value. Windowed, the same clips measure −101 to −137 dB.
- **Opus timing (laptop test, 1 Nov):** at 32 kbps, most clips come out shifted by 1 to 2 samples (at most 45 µs). This is not corrected: it is far below the 10 ms spectrogram step. The reviewer agreed. The full lag distribution is saved (`02_audio/qc_lag_distribution.csv`), and any genuinely larger shift is listed for separate investigation (`02_audio/qc_shifted_clips.csv`).

**Changes from the Stage 0 code review (1 November 2026).** The reviewer found five problems; all are fixed and tested on the laptop:
1. **CLAP input was rounded to int16 and clipped.** See the CLAP line above. A CLAP check (`01_meta/clap_check.txt`) now runs before any embedding is kept and fails if audio above full scale does not reach the model.
2. **A GPU restart would have failed.** Checkpoints were loaded straight onto the GPU, including the random-number states, which must stay on the CPU. They are now loaded on the CPU. A GPU restart check (`01_meta/cnn_check_gpu.txt`) must pass before the Stage 3 queue starts.
3. **A killed worker left its job marked running for ever.** The supervisor now releases the job, records one failure, and the job resumes from its checkpoint. The laptop test kills a worker mid-job to check this.
4. **A failed quality check did not stop Stage 1.** Packing now exits with status 2 and writes no completion marker.
5. **Probabilities were rounded to 6 decimals.** The ESC-50 check restricts predictions to 13 classes and takes the argmax again, and rounding can create ties. Probabilities are now saved at full precision.

Also from the review:
- The CNN's epoch choice is described as checkpoint selection.
- The fragility properties are centred within class, with a penalty check (C = 0.1 to 100, with and without centring).
- The TreeFalling file-name pair is always in the listening list.
- Stage 4 starts with a coverage check (`06_metrics/coverage.csv`).

**Found on the Stage 1 pod (1 November 2026, before preprocessing):**
- **laion_clap must be version 1.1.7.** Without a pin, uv installed 1.1.5, which has no float input path at all (it always rounds to int16 and clips), and which uses the fusion truncation mode even for the non-fusion checkpoint. Version 1.1.7 matches the code the reviewer read. With the real model, the int16 path would have moved the loudest decoded clip (MP3 32 kbps, peak 1.58) to cosine 0.965 against its float embedding.
- **scikit-learn must be version 1.8.0, as on the laptop.** The fold assignment of `StratifiedGroupKFold` depends on the version. With the same seed, 1.8.0 puts 14 to 17 clips of every class in every main fold, while 1.7.2 puts 0, 15, 1, 21 and 38 BirdChirping clips in the five folds. The folds are built once on the laptop (Stage 2); `folds_built_with.txt` records the versions. The pod environment uses Python 3.11 so that it can run 1.8.0 too.
- **The pod reports the host's 256 CPUs but has 32.** Worker counts now come from `RUNPOD_CPU_COUNT`, and each preprocessing worker uses one maths thread.
- **Codec scratch files go to the pod's local disk.** The volume is a network file system, and every clip writes about 20 small files.
- **The pod's ffmpeg is the BtbN static build n8.1.3** (libmp3lame, libopus). Its MP3 output differs slightly from the laptop's build, so the loudest MP3 clip peaks at 1.58 there instead of 1.54. All production versions are made on the pod.

Prompted by fix 5: CNN predictions are now computed in float32 without bf16 autocast. bf16 keeps only 8 bits of precision, so close logits could become ties. Training still uses bf16.

---

## 4. Results by topic

### 4.1 Pre-experiment checks (31 October 2026, before any training)

**Inclusion.** 2,025 clips as distributed, reduced to 1,860 clips (1,290 recordings, 24 classes):
- 150 Handsaw and Chainsaw clips removed;
- 14 other clips stored below 44.1 kHz removed;
- 1 exact duplicate removed.

Files: `00_precheck/fsc22_inventory.csv`, `00_precheck/sample_rate_by_class.csv`.

**Sample-rate shortcut.** On all 2,025 clips, the rule "stored sample rate of 24 kHz or less means Handsaw or Chainsaw" gives:
- 135 true positives, 15 missed, 12 false alarms and 1,863 true negatives;
- sensitivity 0.900, specificity 0.994 and balanced accuracy 0.947;
- for comparison, always answering "other" scores an accuracy of 0.926.

Files: `00_precheck/shortcut_rule_confusion.csv`, `00_precheck/shortcut_rule_metrics.csv`.

**Band-limiting (frozen rule).**
- FSC22 reference set: 1,768 clips (95.1%) are full band, 59 (3.2%) have an edge at 14.5-19.5 kHz, and 33 (1.8%) have an edge below 14.5 kHz (12 of them below 8 kHz). The 92 band-limited clips are spread over 21 classes, at most 12 in one class (Footsteps).
- ESC-50: 347 of the 443 retained clips are full band.

Files: `00_precheck/bandwidth_final.csv` (first pass: `bandwidth_audit.csv`), the spectrum sheets `00_precheck/flagged_*.png`, and the edge steepness in `00_precheck/flagged_steepness_*.csv`.

**Recording level and high-frequency share** (FSC22 reference set):
- 308 clips (17%) are below −40 dBFS and 102 (5.5%) are below −48 dBFS, the noise level of dithered 8-bit audio.
- 171 clips contain clipping.
- 12 stereo clips lose more than 6 dB when their channels are averaged.
- The energy share above 8 kHz correlates with level: Spearman ρ = −0.67 across class medians and −0.42 across clips.
- ESC-50 records several shared classes much louder than FSC22 (Wind by 18 dB, Rain by 11 dB, Clapping by 9 dB), and only 1 ESC-50 clip is below −48 dBFS.

File: `00_precheck/data_checks.csv`. The per-class table is in protocol Appendix D.

### 4.2 Audio versions and storage (Stage 1, 1 November 2026)

**Quality checks** (`02_audio/qc_report.txt`), on 2,467 clips and 29,381 clip-versions:
- All values are finite. Every MP3 decodes to 220,500 samples and every Opus file to 240,000 samples at 48 kHz.
- Energy above each lower rate's cutoff is at most −98.6 dB (8 kHz) and −134.8 dB (32 kHz).
- The 8-bit noise has a median of −48.16 dBFS.
- 13 clips use the louder stereo channel, all as in the pre-check.

**Alignment.** Opus shifts many clips by 1 to 2 samples: 1,436 of 2,303 at 32 kbps, 74 at 64 kbps and 66 at 128 kbps. This is within tolerance and not corrected. The rule failed for 43 clip-versions (35 at 32 kbps, 4 each at 64 and 128 kbps); the follow-up is in `02_audio/qc_shifted_followup.csv`:
- **13 are low-frequency phase only.** Four Wind clips and one Footsteps clip have 76 to 79% of their energy below 20 Hz. Their apparent lag of 122 to 174 samples is identical at all three Opus bitrates and drops to 0 to 2 samples after a 50 Hz high-pass of both signals.
- **28 are sub-frame waveform lags** of 3 to 42 samples (at most 1 ms), with spectrograms aligned. They are tonal or high-frequency sounds (Insect, BirdChirping, Whistling, Squirrel) at 32 kbps, where Opus does not keep the waveform (SDR around 0 to 6 dB).
- **2 have a spectrogram-envelope estimate of ±1 frame,** but waveform lags of only 3 and 10 samples. A real 1-frame shift would need about 441 samples, so this is noise in the estimate.

**Decoded audio above full scale** (kept, not clipped): 130 clips (MP3 128 kbps) up to 286 clips (Opus 32 kbps). The loudest decoded clip, 15_11541 in MP3 32 kbps, peaks at 2.24 with 7,622 samples above full scale; the package's int16 path would have moved its CLAP embedding to cosine 0.958.

**Median signal-to-distortion ratio:**

| | 128 kbps | 64 kbps | 32 kbps |
|---|---|---|---|
| MP3 | 21.5 dB | 19.5 dB | 16.1 dB |
| Opus | 23.2 dB | 16.9 dB | 9.0 dB |

**Storage** (FSC22 main set, `02_audio/storage.csv`):

| Setting | Nominal MB per hour | Measured MB per hour |
|---|---|---|
| Reference | 317.5 | 144.5 (FLAC) |
| 32 kHz | 230.4 | 112.6 (FLAC) |
| 16 kHz | 115.2 | 65.1 (FLAC) |
| 8 kHz | 57.6 | 37.9 (FLAC) |
| 8-bit | 158.8 | 158.8 (WAV) |
| MP3 / Opus 128 kbps | 57.6 | 58.4 |
| MP3 / Opus 64 kbps | 28.8 | 29.2 / 29.3 |
| MP3 / Opus 32 kbps | 14.4 | 14.7 / 14.9 |

Lossless FLAC more than halves the reference. FLAC at 16 kHz (65 MB per hour) is close to 128 kbps MP3 or Opus (58 MB per hour).

**CLAP check** (`01_meta/clap_check.txt`, real model, laion_clap 1.1.7, checkpoint SHA-256 `8053c977…`):
- All hard checks pass.
- Zero-shot names 20 of 24 reference clips (one per class) correctly.

**Near-duplicate candidates** (`01_meta/near_dup_pairs.csv`): 100 pairs.
- 79 are within FSC22 and 21 are between FSC22 and ESC-50; 11 pairs cross class labels.
- Only 4 pairs reach cosine 0.98. The top pair, Squirrel 27_12757 and 27_12758 at cosine 0.999994, is almost certainly one recording under two IDs.
- The TreeFalling file-name pair is in the list by similarity (rank 76, cosine 0.952).
- Listening page: `../work/listen/index.html` (Stage 2).
- **Shape of the list.** There is a gap only after rank 1 (0.99999, then 0.985). Ranks 2 to 100 fall smoothly from 0.985 to 0.948, so no similarity value separates copies from different recordings.
- **Source names of the 100 pairs:**
  - 18 pairs have the same uploader on both sides. Most are numbered parts of one upload series, such as `cicada-insects-…-pm-1` and `-pm-2`, `whistling01` and `whistling04`, and `city-frogs-…-3` and `-6`.
  - One of them, Silence rank 34, has the same title under IDs 79588 and 179588. One ID is possibly a typo of the other.
  - 5 pairs have a side without a Freesound ID: rank 1 and the four TreeFalling pairs.
  - The Thunderstorm cluster (IDs 564987 to 564999 and others) has bare IDs only in FSC22's file names. Freesound shows 564987 and 564994 as THS04 and THS05 by one uploader (below).
- **Listening (user, 1 Nov 2026; `01_meta/near_dup_decisions.csv`).**
  - 17 pairs heard: ranks 1 to 16 (rank 6 left unmarked), plus ranks 34 and 76, flagged by file names.
  - Judged copy: ranks 1, 2, 4, 9, 11, 34 and 76. Different: ranks 3, 5, 7, 8, 10, 12 to 16.
  - Same uploader does not mean copy: of the 8 heard pairs with one uploader, 4 were judged copies (ranks 4, 9, 11, 34) and 4 different (ranks 12, 13, 14, 16). The uploader rule proposed earlier was therefore not used.
- **Waveform screen** (`01_meta/near_dup_waveform.csv`, command `neardup-final`). Correlation over the best-matching overlapping stretch after a 100 Hz high-pass. Similar impulses from independent recordings can also line up, so a middling score does not establish shared audio.
  - Heard as copy: 1.000, 1.000, 0.974 and 1.000 for ranks 1, 4, 9 and 76. Ranks 2, 11 and 34 score 0.01 to 0.04: no shared audio.
  - Heard different: all at most 0.129, which becomes the screening threshold (from 10 pairs; no classifier result informed it).
  - Not heard, strong aligned agreement (no pair scores between 0.53 and 0.96):
    - rank 21, BirdChirping: 0.961. One side is listed with Freesound ID "8"; the other is 27418, a rook roost.
    - rank 35, Lion: 1.000 over 3.8 s. Lion lament 223978 and "angry tiger" 439280 are by different uploaders.
    - rank 71, Wind: 1.000 over 2.5 s; IDs 33195 and 33196.
  - Not heard, flagged by the screen (0.15 to 0.53), 11 pairs: TreeFalling ranks 17, 24 and 27; Firework 40, 59, and with ESC-50 56, 75 and 83; Gunshot 42; Thunderstorm 86; Fire with ESC-50 65.
- **Freesound metadata** (`01_meta/near_dup_source_metadata.csv`, read from freesound.org on 1 Nov 2026):
  - Rank 2: 564987 and 564994 are THS04 and THS05 by piwilliwillski, in one Thunderstorm pack, uploaded the same day with the same recorder.
  - The 4 ESC-50 flags each link different uploaders and upload years. The FSC22 side of ranks 56 and 75 (613672) was recorded on New Year's Eve 2021/22; the ESC-50 sides (119120, 119647) were uploaded in May 2011. Shared audio is very unlikely there.
  - ESC-50 sources 119120 and 119647 are by Suso_Ramallo. FSC22 also has two clips from this uploader's numbered fireworks series (119648 and 119649, rank 14, heard as different from each other). That is a possible session link across the datasets that the Freesound-ID check could not see.
- **Evidence categories** (`01_meta/near_dup_final.csv`, `.txt`, after the colleague's review):
  - shared audio: 7 pairs;
  - suspected same session, by listening: 3 pairs;
  - flagged by the waveform screen: 11 pairs;
  - different, by listening: 10 pairs;
  - no waveform match detected, not heard: 69 pairs.

  The first three categories (21 pairs) are kept for precautionary grouping or exclusion: 17 within FSC22, 4 between FSC22 and ESC-50. This is not a count of confirmed copies.
- **Folds** (`01_meta/folds.csv`, `fold_summary.csv`, built on the laptop with scikit-learn 1.8.0):
  - 1,290 recordings become 1,274 groups; the main folds hold 371 to 373 clips each.
  - Every class has 13 to 30 clips per fold; the widest spread within a class is 5 clips (Silence).
  - ESC-50: 433 clips in use, 337 of them full band. All fragments of the 3 flagged source recordings are excluded, 10 clips in all. Firework keeps 15 of its 24 clips.
  - The colleague checked the folds independently: no group overlap between training and test, or between inner training and validation, in any main or audit fold. Every partition has all 24 (main) or 26 (audit) classes.
  - Rebuilding after the review changed only the ESC-50 use flags for 6 clips; the FSC22 folds and the job list are identical.
- **Job list** (`01_meta/job_list.csv`): 87 jobs (75 CNN cross-validation, 11 CNN final, 1 CLAP job that will skip).

### 4.3 Dataset audit (shortcut use by a trained CNN, recording leakage)
**CLAP regularisation grid (1 Nov 2026, before `analyse`).** C is chosen from 0.001, 0.01, 0.1, 1, 10 and 100 by inner grouped five-fold cross-validation (`code/suarahutan/clap_lr.py`). In the first `clap-lr` run, the lowest value, 0.001, was chosen in 30 of 55 units: all 5 folds for reference and 32 kHz audio, none for 8 kHz (`04_training/clap_lr_tuning.csv`). For every training version, mean inner macro-F1 is highest at C = 0.001 or 0.01 and falls by 0.03 to 0.05 towards C = 100. At 0.001 it is 0.008 higher than at 0.01 for reference audio, so a lower C might score higher still. This matters for Scenario B, where each training version is tuned separately and the grid limits some versions more than others. No verdict or metric had been computed when this was noticed.

The lead author extended the grid to 0.00001, 0.0001 and the six values above, and the whole CLAP step was rerun (protocol change list). Inner macro-F1 falls sharply below 0.001: about 0.73 at 0.0001 for every training version (0.68 to 0.74), and 0.006 at 0.00001, where the model predicts almost a single class. So 0.001 is a genuine optimum, not one cut off by the grid. The same C was chosen in all 55 units as before, and the prediction and leakage-audit files are byte-identical to the first run. The first run's files are kept in `_superseded/2026-11-01/`.

**Leakage audit:** CLAP on reference audio, 10 random and 10 recording-grouped five-fold splits (`03_audit/leakage_clap_summary.csv`). Macro-F1 0.913 (0.908 to 0.918) with random splits and 0.844 (0.838 to 0.849) with grouped splits: a gap of 0.069. So mixing fragments of one recording across training and test folds would overstate macro-F1 by about 0.07.

**Shortcut audit, CNN** (26 classes including Handsaw and Chainsaw, which are stored mostly at 24 kHz; 2,024 clips, out of fold; `03_audit/shortcut_cnn_summary.csv`, `shortcut_cnn_confusion.csv`):

| Model and test audio | Handsaw or Chainsaw found | Other clips labelled Handsaw or Chainsaw | Balanced accuracy | 26-class macro-F1 |
|---|---|---|---|---|
| Native model, native audio | 145 of 150 (0.967) | 6 of 1,874 | 0.982 | 0.686 |
| 12 kHz low-pass model, low-pass audio | 132 of 150 (0.880) | 9 of 1,874 | 0.938 | 0.635 |
| Native model, low-pass audio (other 24 classes only) | | 817 of 1,874 (43.6%) | | |

- **The network uses the cue.** When the other classes' audio is low-passed at 12 kHz, the native model calls 44% of it Handsaw or Chainsaw. "Nothing above 12 kHz" has become part of what those two classes mean to it.
- The two classes stay recognisable without the cue: a model trained and tested on low-passed audio still finds 88% of them, with few false alarms. So the cue is a shortcut on top of real sound content, not the only way to tell them apart.
- The main 24-class CNN shows a similar pattern with Lion in Scenario A. At 32 kHz a diagnostic traces it to the removed bands above 15 kHz (Section 4.4).

### 4.4 Main results: change in group macro-F1 and verdicts
Stage 4, 1 Nov 2026. Coverage check: all 111 planned comparisons complete (`06_metrics/coverage.csv`). Verdicts: `06_metrics/verdicts.csv` (per group, with Bonferroni bounds from 100,000 paired recording-level bootstrap draws) and `verdicts_combined.csv`; percentiles of every Δ in `bootstrap_delta_quantiles.csv`. CNN Scenario A uses seed 1. The first run used 10,000 draws; its tables are in `_superseded/2026-11-01/06_metrics/` (see "Number of bootstrap draws" below).

**Reference scores (FSC22, 1,860 clips, out of fold):**

| Model | Macro-F1 | Animal | Environment | Human activity | Accuracy |
|---|---|---|---|---|---|
| CLAP + logistic regression | 0.838 | 0.761 | 0.808 | 0.905 | 0.846 |
| CNN, seed 1 (seeds 2 and 3) | 0.634 (0.661, 0.666) | 0.590 | 0.544 | 0.711 | 0.658 |

**Settings acceptable for all three groups** (lower Bonferroni bound above −0.02 in every group):

| | Scenario A (reference-trained model, reduced test audio) | Scenario B (model trained on the reduced audio) |
|---|---|---|
| CLAP | 32 kHz; Opus 128 kbps | 32 kHz |
| CNN | none | none |

Storage against the reference (705.6 kbps, about 4.2 days on 32 GB): 32 kHz 72.6% (5.8 days); Opus 128 kbps 18.1%, about 82% smaller (23 days); nominal bit rates, `02_audio/storage.csv`. 32 kHz is an expected pass for CLAP, whose front end uses only 50 Hz to 14 kHz (protocol 5.4). The informative result is Opus 128 kbps with a reference-trained model (Scenario A).

**CLAP, Scenario A:**
- Acceptable in all groups: 32 kHz (Δ 0.000 to +0.002) and Opus 128 (Δ 0.000 to +0.003).
- Acceptable in some groups: MP3 128 (human), Opus 64 (environment and human). Opus 64 for animal sounds is borderline: lower bound −0.0203, 1.8 Monte Carlo standard errors below the margin (see below).
- Too much loss: environmental sounds at 8-bit (Δ −0.084, bounds to −0.151) and at 8 kHz (Δ −0.100, to −0.172).
- Everything else is not established: the point losses are small for MP3 and Opus (−0.045 to +0.017), but the bounds reach below −0.02.
- The 8-bit check at best-case gain (supplementary) loses less than plain 8-bit (Δ −0.021 to −0.042 against −0.048 to −0.084) and is not established in any group.

**CLAP, Scenario B:** acceptable in all groups at 32 kHz only. Opus 64 is acceptable for environmental and human sounds; for animal sounds its lower bound is −0.0206, so not established (with 10,000 draws it was −0.0198, acceptable). Opus 128 is acceptable for animal and human sounds, MP3 128 and MP3 64 for human sounds. No setting shows too much loss. 8 kHz and 8-bit have the largest point losses (−0.023 to −0.062), not established.

**CNN, Scenario A: too much loss for every setting and every group** (Δ −0.115 to −0.343; every upper bound below −0.02), including 32 kHz (Δ −0.173 to −0.217) and Opus 128 (−0.125 to −0.179). Seed 1's reference macro-F1 0.634 falls to 0.35 to 0.49. The other two seeds behave the same (`06_metrics/seed_spread_cnn_reference.csv`). Checks of this result (Stage 4 review, point 2):
- The audio versions passed the Stage 1 checks: aligned within 2 samples, and energy above each cut-off below −60 dB (`02_audio/qc_report.txt`).
- CLAP loses nothing at 32 kHz, and the CNN trained on each setting (Scenario B) comes close to its reference score. Neither rules out a problem specific to the reference model's preprocessing or normalisation.
- The errors are not random. Under every setting that removes high frequencies, the reference-trained CNN predicts Lion for 14 to 26% of clips (4.2% under reference audio; Lion is 4.0% of clips). Under 8-bit audio it predicts Rain for 17% (5.0% under reference; Rain is 4.0%). Shares pooled over the three seeds. This is consistent with the network reading missing high frequencies as Lion and quantisation hiss as Rain. The 26-class shortcut audit shows a similar pattern (Section 4.3).

**Diagnostic at 32 kHz** (1 Nov 2026, Stage 4 review point 2; `code/suarahutan/cnn_diag.py`, `03_audit/cnn_band_diagnostic*`). The five saved seed-1 reference models were run on the CPU, on the cached features of all 1,860 clips; no retraining.
- **The setup reproduces the saved results:** predictions agree with the saved GPU predictions on every clip, for reference and 32 kHz audio (macro-F1 0.634 and 0.446).
- **Band groups are defined by each mel filter's support** (`03_audit/cnn_band_diagnostic_bands.csv`): "below 15 kHz" is bands 0 to 114, whose upper edges are at most 14.5 kHz; "15 to 16 kHz" is bands 115 to 118; "above 16 kHz" is bands 119 to 127, whose lower edges are at least 16.0 kHz. The 13 exchanged bands (115 to 127) have upper edges above 15 kHz, but together they cover 14.1 to 22.05 kHz. The diagnostic therefore locates the loss in these upper mel features, not exactly in physical frequencies above 15 kHz (manuscript review, 1 Nov 2026).
- **Below 15 kHz the two feature versions are the same** (115 of 128 mel bands): mean absolute difference 0.038 natural-log units (about 0.17 dB), 0.008 SD after each fold's normalisation. 0.8% of 32 kHz values fall below the training 1st percentile of their band, against 1.0% of reference values.
- **Above 16 kHz the 32 kHz values lie outside almost all training data** (9 bands): 9.6 log units (about 42 dB) lower than reference, 3.3 SD below the training mean after normalisation, and 99.5% below the training 1st percentile of their band. None is below the training minimum, because band-limited training clips reach the same floor. The 4 bands between 15 and 16 kHz are in between (30% below the 1st percentile).
- **Exchanging only the 13 bands above 15 kHz reproduces and removes the loss:**

  | Features given to the reference models | Macro-F1 | Accuracy | Predicted Lion | Same prediction as reference |
  |---|---|---|---|---|
  | Reference | 0.634 | 0.658 | 4.4% | 100% |
  | 32 kHz | 0.446 | 0.476 | 17.6% | 58.0% |
  | Reference, bands above 15 kHz from 32 kHz | 0.445 | 0.476 | 17.7% | 57.8% |
  | 32 kHz, bands above 15 kHz from reference | 0.634 | 0.659 | 4.4% | 99.6% |

- **The prior expectation was a class-median statement.** The largest class median share of energy above 16 kHz is 0.24% (Fire; protocol Appendix D, `02_audio/descriptors.csv` column `hf_16k`). Clips vary more: 133 of 1,860 have more than 1% above 16 kHz, 6 more than 10%, and 2 Insect clips more than 60% (maximum 72.9%).
- **Conclusion for 32 kHz:** the loss comes entirely from the 13 highest mel bands (14.1 to 22.05 kHz), which the setting almost empties. The rest of the spectrum and the preprocessing are not involved. After the reference fold's per-band normalisation, those bands fall far below the values the model was trained on, and the models respond with a shift towards Lion. Other settings were not diagnosed; MP3, Opus and the lower sample rates show the same Lion shift, but 8-bit audio (Rain) is a different change.

**CNN, Scenario B: inconclusive.** Matched training restored point performance close to the reference (Δ −0.020 to +0.064), but the confidence bounds did not establish preservation within the predefined margin (lower bounds −0.024 to −0.090). The intervals are conditional on the fitted models and do not capture training variability; the reference model alone varies by 0.03 in macro-F1 across three seeds.

**Number of bootstrap draws** (Stage 4 review, point 1; protocol change list). The colleague repeated CLAP Scenario B, Opus 64, animal with 100,000 draws (same seed and procedure) and found a lower bound of −0.02061 instead of −0.01976, which changes the verdict. All tables now use 100,000 draws; the first 10,000 are the same draws as before.
- Point estimates are unchanged. Bounds moved by up to 0.0028 (0.0043 without band-limited clips).
- 2 of 168 verdicts changed: CLAP Scenario B, Opus 64, animal (acceptable to not established; −0.02061, as the colleague found) and the CNN Scenario B, 32 kHz row over all 24 classes, which is not part of a comparison family (acceptable to not established, −0.0200).
- Combined verdicts: 3 settings acceptable for all three groups (CLAP A: 32 kHz and Opus 128; CLAP B: 32 kHz), 13 with too much loss in at least one group, 26 with acceptance not established for all groups.
- **Precision of the bounds nearest the margin** (the 100,000 draws split into 10 blocks of 10,000; standard error of the 100,000-draw percentile about SD/√10; one-off script, not part of the pipeline):

  | Comparison | Lower bound | Monte Carlo SE | Distance to −0.02 |
  |---|---|---|---|
  | CLAP A, Opus 64, animal | −0.02034 | 0.00019 | 1.8 SE below |
  | CLAP B, Opus 64, animal | −0.02061 | 0.00014 | 4.4 SE below |
  | CLAP B, Opus 128, environment | −0.02118 | 0.00013 | 8.8 SE below |
  | CLAP A, Opus 64, environment | −0.01805 | 0.00010 | 19.8 SE above |

  Only CLAP A, Opus 64, animal is not settled numerically even at 100,000 draws; it decides whether Opus 64 counts as acceptable for all three groups in Scenario A. The rule fixed now (100,000 draws, this seed) gives "not established"; it is reported as borderline.

### 4.5 Per-class results
Scenario A, change in recall per class (`07_fragility/class_level.csv`; confusion matrices in `06_metrics/confusion_fsc22.csv`).
- **CLAP:** 11 of 24 classes lose at least 0.10 recall in some setting. The largest losses are environmental sounds at 8 kHz (Rain −0.31, Wind −0.25, Insect −0.20, Fire −0.15) and Wind at MP3 32 kbps (−0.28). Under 8-bit audio, BirdChirping (−0.20), Chop (−0.19), VehicleEngine (−0.16) and Helicopter (−0.15) lose most. BirdChirping gains recall under MP3 32 and Opus 32 (+0.21 and +0.24), so heavily compressed clips from other classes are probably being called BirdChirping; not yet checked in the confusion matrix.
- **CNN:** at 32 kHz and Opus 128, Rain (−0.60 and −0.59), WingFlaping (−0.56, −0.57), Speaking (−0.55, −0.47) and Generator (−0.45, −0.44) lose most, while Lion gains (+0.07, +0.08), in line with the Lion over-prediction (Section 4.4). Under 8-bit audio the pattern reverses for these two classes: Lion loses most (−0.65) and Rain gains (+0.15).

### 4.6 Fragility (exploratory)
Scenario A. High-frequency share is the energy share above 8 kHz (above 4 kHz for the 8 kHz setting); recorded level is RMS in dBFS (`02_audio/descriptors.csv`).

**Class level** (Spearman correlation across 24 classes between recall change and the class medians; `07_fragility/class_correlations.csv`, Figure 3):
- **CLAP:** no association with either property in any setting (ρ −0.30 to +0.31, all p > 0.14).
- **CNN:** recall change is weakly negative with high-frequency share in every setting that removes high frequencies (ρ −0.30 to −0.44), and near zero under 8-bit (ρ −0.06). Only MP3 32 reaches p < 0.05 (ρ −0.44, p = 0.03), uncorrected for 44 tests.

**Clip level** (clips correct under reference audio; outcome: wrong under the setting; penalised logistic regression with class indicators, properties centred within class; 2,000-draw recording bootstrap; `07_fragility/clip_level_coefficients.csv`). Log-odds per within-class standard deviation, 95% interval:
- **8-bit audio, recorded level, both models:** quieter clips are much more likely to become wrong. CLAP −0.69 (−0.88 to −0.48; 172 of 1,574 clips become wrong) and CNN −0.58 (−0.75 to −0.43; 508 of 1,223). This fits the 8-bit noise floor near −48 dBFS, which is relatively louder on quiet recordings. At best-case gain the effect is much smaller (CLAP −0.04, CNN −0.13; intervals include 0).
- **CNN, Opus 128, 64 and 32, high-frequency share:** clips with more energy above 8 kHz are less likely to become wrong (−0.30 to −0.33; intervals −0.49 to −0.14). One reading: Opus removes only the top band, so clips with much high-frequency energy keep enough of it not to look like Lion to the network. Not tested further.
- **CLAP, Opus 32:** high-frequency share −0.34 (−0.63 to −0.02), from 60 clips becoming wrong.
- Not fitted: CLAP at 32 kHz (no clip becomes wrong) and Opus 128 (one clip).
- **Penalty check** (`clip_level_penalty_check.csv`): the 8-bit level effect holds for C = 0.1 to 100, centred or not (CLAP −0.60 to −0.93, CNN −0.48 to −0.79). The CNN's Opus high-frequency effect holds with centring (−0.24 to −0.35) but shrinks to −0.06 to −0.10 without centring at C = 0.1.

### 4.7 ESC-50 external check
Final models trained on all 1,860 FSC22 clips, tested on the 13 classes shared with ESC-50 (`08_esc50/esc50_13class_metrics.csv`; 433 clips, 337 of them primary). Reference audio:

| Model | ESC-50, 433 clips | ESC-50 primary, 337 | FSC22, same 13 classes (967 clips, out of fold) |
|---|---|---|---|
| CLAP | 0.924 | 0.927 | 0.901 |
| CNN (seed 1) | 0.554 | 0.580 | 0.693 |

- On all 433 clips, CLAP scores as on FSC22 (0.924 against 0.901), while the CNN loses about 0.14 (0.554 against 0.693). On the 337 primary clips: CLAP 0.927, CNN 0.580. The figures below use all 433 clips.
- Scenario A on ESC-50 repeats the FSC22 pattern. CLAP stays at 0.895 to 0.927 except 8 kHz (0.858). The CNN drops at every setting: least at 8-bit (0.528), most at 8 kHz (0.321) and 16 kHz (0.370).
- Scenario B: CLAP 0.862 to 0.933. The CNN ranges from 0.483 (Opus 128 and 32) to 0.618 (MP3 64), against 0.554 for reference; single seed, no bounds.
- **CLAP's pretraining data, checked 1 Nov 2026 (Stage 4 review, point 4):** LAION-Audio-630K has a Freesound "no overlap" version with ESC-50, FSD50K, UrbanSound8K and Clotho samples removed (github.com/LAION-AI/audio-dataset, `laion-audio-630k`). Neither the CLAP README nor the paper (arXiv 2211.06687) says which version trained `630k-audioset-best.pt`; the paper's exclusion statements concern its evaluations. FSC22 is also drawn from Freesound and is not on that exclusion list. So overlap with either dataset is possible but not established. It is kept as a limitation: it could affect CLAP's absolute scores and its estimated tolerance to reduction, and paired comparisons do not guarantee that it cancels out.

### 4.8 Training variability and sensitivity analyses
- **CNN seeds** (reference model, three seeds; `06_metrics/seed_spread_cnn_reference.csv`): reference macro-F1 0.634, 0.661 and 0.666. Under reduced test audio the seeds differ by up to 0.09 (for example 16 kHz: 0.383 to 0.468), but all lose at least 0.12.
- **Without the 92 band-limited clips** (1,768 full-band clips; `06_metrics/verdicts_fullband_only.csv`; 100,000 draws): 1 of 126 group verdicts changes, and no combined verdict.
  - CLAP Scenario A, 8-bit, human activity: not established becomes too much loss (Δ −0.048 becomes −0.051).
  - With 10,000 draws a second one changed, CLAP Scenario B, Opus 64, animal (acceptable to not established). With 100,000 draws it is not established with and without these clips.

### 4.9 Compute measurements
On the laptop (i5-8265U, one process), preparing all 11 versions of one clip takes 1.38 s, including its spectrograms and 48 kHz copies. MP3 and Opus calls to ffmpeg take 80% of that time. File: `01_meta/benchmark_preprocess_laptop.txt`.

**On the Stage 1 pod** (RTX 3090, 32 vCPU), from `01_meta/run_log.csv`:
- **Preprocessing:** 100 chunks in about 2.5 minutes with 32 workers. Codec scratch files had to be on the pod's local disk; on the network volume, chunks took twice as long.
- **CLAP:** all 1,098 chunk-versions (2,303 clips × 12 or 11 versions) embedded in 231 s on the GPU.
- **Packing and quality checks:** about 1.5 minutes.
- **Volume:** peaked at about 45 GB, the quota. After cleaning it holds 10 GB: features 3.6 GB, encoded audio archive 2.3 GB, environment and caches about 4 GB.
- **Pod stopped** by the lead author from the RunPod console after Stage 1, after about 1.6 hours in total (about $0.80 at $0.50/hour). The automatic self-stop (`runpodctl stop pod`, used at the end of Stage 3) has therefore not been tried yet.

**Stage 3 pod** (`pod-2`, RTX 3090, 32 vCPU, EU-CZ-1, same volume), started 1 Nov 2026:
- **Pod-stop access:** with the pod's own key, `runpodctl get pod` lists this pod as RUNNING. A real stop was not tried first, because it would have ended this pod; the end of the queue is its first real use.
- **Line endings:** `run.sh`, `setup_pod.sh`, `config.py` and `clap_embed.py` had Windows line endings on the laptop, and `run.sh` would not start on the pod. All code files were converted to Unix line endings and uploaded again.
- **GPU restart check passed** (`01_meta/cnn_check_gpu.txt`, about 1.5 minutes).
  - The restarted run and the uninterrupted run gave the same class for 53.5% of clip-versions after 3 epochs.
  - A second uninterrupted run, made to put this number in context, agreed with the first on 46.1%, and with the restarted run on 44.2%. So the restart adds nothing beyond normal run-to-run variation on the GPU.
  - After 3 epochs the models are still weak (validation macro-F1 0.35 to 0.52), and small numerical differences change many predictions. The training losses of the three runs differ already at epoch 1 (1.867, 1.906, 1.873).
- **Trainings at once on the GPU** (check job, 10 epochs per run, one run of each setting; `logs/smoke_summary.txt` on the volume):

  | At once | Seconds per epoch | Other seconds per job | Estimated 60-epoch job | Estimated jobs per hour | Peak GPU memory |
  |---|---|---|---|---|---|
  | 1 | 0.62 | 14.7 | 52 s | 69 | 2.4 GB |
  | 2 | 1.10 | 16.9 | 83 s | 87 | 5.6 GB |
  | 4 | 2.28 | 23.6 | 161 s | 90 | 11.8 GB |
  | 6 | 3.30 | 31.9 | 230 s | 94 | 16.5 GB |

  4 workers were chosen. Their throughput is within 5% of 6 workers, a difference smaller than one run can resolve, and they leave more GPU memory free for the larger audit and final jobs. "Other seconds" covers loading features from the volume, predicting 13 test versions and saving.
- **torch.compile was not used.** It needs Triton, which is not installed in the environment. Not tested further: in jobs of about 50 s, of which about 15 s are not training, compile time would probably outweigh any gain.
- **Queue started** at 06:50 UTC (pod clock) with `./run.sh stage3 4`. The CLAP job found every version already packed and finished at once.
- **Queue finished** at 07:56:54 UTC, 66 minutes after it started (`01_meta/run_log.csv`): 87 of 87 jobs done, none failed, every CNN job ran all its planned epochs. Progress was read every 3 minutes from the laptop (`./run.sh status`).
- **Job times** (`04_training/jobs_summary.csv`, `training_curves.csv`; 4 jobs at once):

  | Jobs | Number | Seconds per job | Epochs | Seconds per epoch | Other seconds | Training clips |
  |---|---|---|---|---|---|---|
  | Cross-validation, main (24 classes, 13 test versions) | 65 | 185 | 60 | 2.60 | 28.7 | 1,188 |
  | Cross-validation, shortcut audit (26 classes, 2 test versions) | 10 | 194 | 60 | 2.81 | 25.6 | 1,291 |
  | Final models (all FSC22 main clips, ESC-50 test) | 11 | 149 | 38 on average | 3.77 | 7.0 | 1,860 |

  The average job took 181 s, against 161 s estimated from the 10-epoch test runs, so the queue ran at about 80 jobs per hour instead of 90. The difference is in the epochs: 2.72 s on average against 2.28 s in the test. Main jobs, the same size as the test job, were 14% slower per epoch. The cause was not looked into; it cost about 8 minutes.
- **Prediction counts match the job list:** FSC22 main 314,340 rows (each test clip once per model and test version), shortcut audit 8,096, ESC-50 52,393 (433 clips × 11 test versions × 11 final models). The coverage check in `analyse` repeats this in Stage 4.
- **Self-stop worked on its first real use.** The supervisor log (`logs/pod/stage3.log`) ends with "collected 87 finished jobs", then "stopping pod pod-2" at 07:57:19 UTC and `runpodctl`'s reply that the pod was stopped. The laptop watcher found SSH refused at 08:00 UTC.
- **Pod time:** about 1.3 hours, from the SSH command (06:40 UTC) to the stop at 07:57 UTC, so about $0.65 at $0.50/hour. The pod was started a little earlier; RunPod's bill gives the exact figure.
- **Download:** a CPU pod on the same volume, started by the lead author after the stop. Downloaded: the 8 new or extended files in `results/` (the pod's `run_log.csv` and `INDEX.csv` only added rows to the laptop copies), all CLAP embeddings (110 MB, to `work/emb`, which Stage 4 reads), and the supervisor, worker and per-job logs (`work/pod_stage3`). Every file was checked against a SHA-256 list made on the pod. Left on the volume: model weights (about 1.9 GB), features, encoded audio and check runs; Stage 4 does not need them.
- **Software versions:** the Stage 3 pod (host `fa91d080193f`) used the same environment on the volume as Stage 1 (`01_meta/software_versions_1b3299541d2f.txt`); `versions` was not rerun on it.

**Stage 4 on the laptop** (i5-8265U, 8 parallel jobs; `01_meta/software_versions_DESKTOP-FQ00KQG.txt`):
- `clap-lr`: 11 minutes with 6 values of C, 13 minutes with 8. About 60% of the time is the leakage audit.
- `analyse`: 4 minutes with 10,000 bootstrap draws for each of 42 model, scenario and setting combinations, twice (all clips and full band only); 27 minutes with 100,000 draws, while the CNN diagnostic ran alongside.
- `cnn-diagnostic`: 9 minutes on the CPU for five models, 1,860 clips and four feature conditions.
- `fragility`: 59 minutes, almost all in the recording bootstrap of the clip-level models (20 model and setting combinations, each refitted 2,000 times on 1,223 or 1,574 clips). `../docs/Compute_Workflow.md` expected minutes.
- `figures`: 10 seconds.

### 4.10 Sound-group confusion (12 December 2026)

`06_metrics/group_confusion.csv`, written by `code/group_confusion.py` from the saved predictions for Figure 4 of the paper (Table 5 in release v1.0.1), drawn by `papermanuscript/draw_group_confusion.py`. The recording-level figure is now Figure 5. No model was run. Scenario A, CNN seed 1. At 32 kHz the CNN assigned 32.0% of environmental and 18.6% of human-activity clips to animal classes (19.3% and 6.0% at reference). At 8-bit it assigned 29.4% of animal and 25.2% of human-activity clips to environmental classes (5.6% and 2.4%). CLAP's group counts at 32 kHz equal its reference counts; at 8-bit 12.1% of animal clips went to environmental classes (4.0%). Descriptive only; not part of the verdicts.

### 4.11 Storage decision table (13 December 2026)

`code/storage_decision_table.py` joins `02_audio/storage.csv` with `06_metrics/verdicts.csv` into `06_metrics/storage_decision_table.csv` (no model run). It is Table 3 of the paper. Each verdict cell lists the sound groups marked Acceptable; the best-case-gain setting is left out because a recorder cannot use it.
