# How much audio quality does AI need? Recording settings and sound recognition for low-cost forest monitoring

**Research description and study protocol, RESTI version**
Version 0.3, 31 October 2026, with the dated amendments listed below.

**About this public copy.** This is the analysis plan that the study followed, written before any model was trained. Parts on journal requirements, fees, paper layout, the reference plan and the work schedule were removed, because they do not affect the science. The methods, the decision rule and every amendment are unchanged. Review notes from colleagues stay private, so they are mentioned but not included. The working title of the study at that time appears below; the paper's final title is different.

**Changes in version 0.3** (pre-experiment data checks and a colleague's review, 31 October 2026)
- The acceptance rule is stated in group macro-F1 throughout (a fall of no more than 0.02); accuracy is secondary.
- The band-limiting rule is fixed before any training; no clips are removed for it, and a sensitivity analysis is added.
- Comparison families, three verdicts, a paired recording-level bootstrap and the limits of the bounds are stated.
- Every internal validation split is grouped by recording; ESC-50 is never used to choose anything.
- The shortcut audit reports a confusion matrix and tests whether a model uses the cue; the leakage audit is repeated over 10 splits.
- The fragility analysis uses both recording properties in every analysis, only clips correct under the reference, and a recording-level bootstrap; it is described as exploratory.
- An 8-bit check at best-case gain is added; the CLAP checkpoint and preprocessing are fixed; expectations for ESC-50 are stated in advance.
- Compute plan added (`docs/Compute_Workflow.md`, 1 November 2026). Two CNN details were fixed before any spectrogram is cached: a 46 ms window, and best-epoch selection over 60 epochs. The GPU estimate was revised from 7-12 to 1-2 hours.
- A colleague's review of the pipeline code (1 November 2026, before any feature was made) led to four method changes:
  - CLAP receives audio as floating point, without the package's default rounding to 16-bit integers, which clips audio above full scale (Section 5.4).
  - The CNN's epoch choice is described as checkpoint selection (Section 5.4).
  - The clip-level fragility model centres both properties within each class and reports a penalty check (Section 5.7).
  - Pairs whose file names suggest one recording are added to the near-duplicate listening check (Section 5.1).

  The engineering fixes from the same review are listed in `results/RESULTS_NOTES.md`, Section 3.
- **Amendment to the near-duplicate check** (1 November 2026, after CLAP embeddings and before any classifier was trained):
  - Listening stopped after the 16 most similar pairs and two pairs flagged by their file names; one pair among the 16 was left unmarked.
  - A waveform screen covers all 100 pairs. Each pair's evidence is recorded, and ESC-50 exclusions apply to whole source recordings (Section 5.1).
  - The colleague's review of this step led to the evidence categories and the source-level exclusion (a private review note).
- **Amendment to the CLAP regularisation grid** (1 November 2026, after the first CLAP logistic-regression run and before any metric or verdict was computed):
  - The first run chose C from 0.001 to 100 (six values, factors of ten). It chose 0.001, the lowest value, in 30 of 55 training-version and fold units, and in all five folds for reference audio, so the grid may have cut off the best C.
  - The grid now runs from 0.00001 to 100 (eight values), and the whole CLAP step was rerun: Scenario A and B models, the ESC-50 final models and the leakage audit.
  - Before the decision, the first run's leakage-audit summary and its reference accuracy had been seen; no change in macro-F1 and no verdict had been computed. The first run's files are kept in `results/_superseded/2026-11-01/`.
  - Outcome: inner macro-F1 falls sharply below 0.001 (about 0.73 at 0.0001; at 0.00001 the model predicts almost a single class). No unit changed its C, and every prediction and audit file is identical to the first run.
- **Numerical refinement of the bootstrap** (1 November 2026, after the colleague's review of the first Stage 4 results): 100,000 resamples instead of 10,000, same seed and procedure. At 10,000 one bound (CLAP, Scenario B, Opus 64 kbps, animal sounds) lay within 0.001 of the margin, and its verdict changed with the number of draws (a private review note). The final tables use 100,000; the 10,000-draw tables are kept in `results/_superseded/2026-11-01/`.

---

## 2. Research description

**Problem.** Sound-based forest monitoring stations record around the clock, and audio files are large. At common default settings (44.1 kHz, 16-bit), one station fills a 32 GB memory card in about 4 days and produces more than 200 GB per month to store or transmit. System designers can shrink files by lowering the sample rate or bit depth, or by compressing the audio (MP3, Opus). Smaller files are cheaper, but existing evidence does not establish a consistent sound-group comparison under these conditions: how much each setting costs in automatic sound recognition, and which kinds of forest sounds suffer most.

**Research questions.**
1. How small can forest audio files become while AI sound recognition stays within 0.02 macro-F1 of full-quality audio?
2. Are some sounds more fragile than others: animal, environmental (nature) or human-activity sounds?
3. Which measurable properties of a recording (how much of its energy lies at high frequencies, how loud it was recorded) are associated with fragility?

**Approach.** We use the public FSC22 forest sound dataset, regrouped into animal, environmental and human-activity sounds (1,860 clips, 24 classes). Ten everyday recording settings are simulated, from lower sample rates (32, 16 and 8 kHz) to 8-bit audio and MP3 or Opus compression (128, 64 and 32 kbps). Two common ways of building an audio classifier are compared: a convolutional neural network (CNN) trained on spectrograms, and a pretrained audio model (CLAP) used as a feature extractor. Each is tested in two realistic scenarios: an existing model that receives lower-quality audio, and a model trained for the lower-quality recorder. A setting is called acceptable when group macro-F1 (a class-balanced recognition score) falls by no more than 0.02, judged with confidence bounds that account for testing ten settings.

**Dataset audit.** Before the experiment, we audited FSC22 and found two pitfalls that can inflate reported results. All Handsaw clips and most Chainsaw clips are stored at 24 kHz while 99% of other clips are stored at higher rates, so the stored sample rate alone separates these two classes from the rest (balanced accuracy 0.95). Many clips are also cut from the same original recording. We test whether a trained model actually uses the sample-rate cue, report the observed gap between random and recording-grouped data splits, and exclude the two classes and use grouped splits in the main experiment.

**Expected outputs.** A practical decision table for system designers (setting, file size, days of recording per memory card, macro-F1 change, verdict per sound group); evidence on which sounds are fragile and which recording properties go with it; and a short, general lesson on data leakage and shortcut learning in public datasets.

**Contributions.**
1. A controlled benchmark of how ten recording settings affect AI recognition of forest sounds, expressed in storage terms a system designer can use.
2. Evidence on which sound groups are most sensitive and which recording properties are associated with it.
3. A comparison of two model-building approaches and two deployment scenarios under the same settings.
4. A dataset audit showing how a sample-rate shortcut and recording reuse can inflate results on a public benchmark.

**Keywords (draft):** audio quality, recording settings, sound recognition, forest monitoring, artificial intelligence

---

## 3. Draft abstract (results as placeholders, about 230 words)

Forest monitoring stations that record sound continuously produce large audio files, which raises storage and transmission costs for low-cost Internet of Things deployments. Lowering the sample rate or bit depth, or compressing the audio, shrinks files, but its effect on automatic sound recognition is unclear. This study measures how ten common recording settings affect the recognition of animal, environmental and human-activity sounds in forests. Using 1,860 clips from 24 classes of the public FSC22 dataset, we compared a spectrogram-based convolutional neural network and a pretrained audio model (CLAP) in two scenarios: an existing model receiving lower-quality audio, and a model trained on the same lower-quality audio. A setting was judged acceptable when group macro-F1 fell by no more than 0.02, using five-fold cross-validation grouped by original recording and simultaneous confidence bounds; 347 clips from the ESC-50 dataset served as an external check. [Result 1: the cheapest acceptable setting and its file-size reduction.] [Result 2: the most sensitive sound group and the recording property associated with its losses.] An audit of the dataset also showed that the stored sample rate alone separated two classes from the rest (balanced accuracy 0.95) [and whether the network used this cue], and that random data splits scored [Z] higher in macro-F1 than recording-grouped splits. The results give designers of acoustic monitoring systems a practical guide for choosing recording settings, and show why public datasets should be audited before benchmarking.

---

## 4. Scope of claims

**Supported:** which simulated settings keep group macro-F1 on FSC22 within the margin, per sound group, model and scenario; which recording properties are associated with larger losses (exploratory); whether the direction of effects holds on 13 overlapping ESC-50 classes.

**Not supported:** performance of real recorders in the field, detection range, or battery life. Storage per hour and days per memory card are calculated from the settings; energy use depends on recorder hardware and is not measured. Causal claims about why a sound is fragile. ESC-50 checks 13 of the 24 classes, so it does not confirm the whole decision table.

**Stated limitations of the data:** the reference audio is not pristine (5% of clips show earlier band-limiting and 9% contain clipping; both are reported); recorded levels reflect each uploader's gain setting; CLAP may have heard some source recordings during pretraining (Section 5.4).

---

## 5. Methods

### 5.1 Dataset

FSC22 [Bandara et al., 2023] contains 2,025 five-second clips in 27 classes, collected from Freesound. Classes are regrouped as follows.

| Group | Classes | Clips | Original recordings |
|---|---|---|---|
| Animal | BirdChirping, Frog, Insect, Lion, Squirrel, WingFlaping, WolfHowl (7) | 521 | 325 |
| Environmental | Fire, Rain, Silence, Thunderstorm, WaterDrops, Wind (6) | 450 | 224 |
| Human activity | Chop (Axe + WoodChop), Clapping, Firework, Footsteps, Generator, Gunshot, Helicopter, Speaking, TreeFalling, VehicleEngine, Whistling (11) | 889 | 741 |
| **Total** | **24** | **1,860** | **1,290** |

**Inclusion flow**

| Step | Clips | Reason |
|---|---|---|
| FSC22 as distributed | 2,025 | |
| Remove Handsaw and Chainsaw | 1,875 | Stored mostly at 24 kHz, so the sample rate reveals the class (Section 5.2) |
| Remove other clips stored below 44.1 kHz | 1,861 | They cannot be reduced from a full-quality version |
| Remove one exact duplicate | 1,860 | Identical copy of a Helicopter clip |
| Band-limiting check | 1,860 | Rule fixed before any training; band-limited clips are kept and flagged (below) |
| Near-duplicate check | 1,860 | 21 of the 100 checked pairs are kept for precautionary grouping or exclusion (below). In FSC22 they merge 1,290 recordings into 1,274 groups. ESC-50 loses 10 clips from 3 source recordings |

Axe and WoodChop are merged because 27 original recordings were split between the two labels. BirdChirping, Silence and Fire come from only 11, 13 and 14 original recordings, so their individual results are imprecise; conclusions are drawn per group.

**Earlier band-limiting (rule fixed on 31 October 2026, before any model was trained).** Some uploads were band-limited before they reached Freesound, for example by earlier MP3 encoding. An automatic detector finds the lowest frequency above 2 kHz where the spectrum falls by at least 25 dB within 500 Hz and never recovers. Every edge it found below 16 kHz was inspected on a spectrum plot. Edges on tonal sounds (whistles, cricket calls, one frog and one speech clip, one squirrel call) were false alarms; they were discarded and the search was repeated above them. A clip is full band when no edge below 19.5 kHz remains. Result: 1,768 clips (95.1%) are full band, 59 (3.2%) have an edge at 14.5-19.5 kHz typical of earlier MP3 encoding, and 33 (1.8%) have an edge below 14.5 kHz (12 of them below 8 kHz). The 92 band-limited clips are spread over 21 classes (at most 12 in one class, Footsteps), so unlike the Handsaw case they do not mark a class. They are kept, because removing them would select clips by the property studied in Section 5.7; a sensitivity analysis repeats the main verdicts without them.

**Near-duplicates (rule fixed in advance).** Grouping uses Freesound IDs, so the same audio uploaded under two IDs would escape it. After CLAP embeddings are computed and before any classifier is trained, the 100 most similar pairs of clips from different recordings (cosine similarity), and any further pairs at 0.98 or above, are checked by listening. Clips without a Freesound ID whose file names share a number of six or more digits are also checked, whatever their similarity; one such pair is known (TreeFalling, `tree-felli_07058029.wav` and `felli_07058029.wav`). Confirmed copies are merged into one recording group (within FSC22) or removed from the ESC-50 set (ESC-50 clips that copy FSC22 clips). Folds are created after this step.

**Near-duplicate check as carried out (amendment, 1 November 2026, before any classifier was trained).**
- **Listening.** Listening covered 17 pairs: the 16 most similar (one left unmarked) and the two file-name pairs (TreeFalling, and a Silence pair with the same title under IDs 79588 and 179588).
  - 7 of the 17 were judged copies.
  - Past rank 1, similarity fell smoothly from 0.985 to 0.948. No cut-off separated copies from different recordings, and copies were also judged at ranks 34 and 76. Listening to the remaining pairs was therefore replaced by a waveform screen.
- **Waveform screen.** For every pair, both reference clips are high-passed at 100 Hz, candidate time offsets are found by whitened cross-correlation, and the correlation over the overlapping stretch (at least 1 s) is kept.
  - Similar impulses from independent recordings (shots, bangs) can also line up, so a middling score does not establish shared audio. The screen is a precautionary flag, not a validated duplicate detector.
  - The screening threshold is the highest score among the pairs heard as different, 0.129. It comes from 10 pairs; no classifier result informed it.
- **Evidence categories.** Each pair is placed in the first category that applies:
  - **Different by listening:** 10 pairs.
  - **Shared audio:** 7 pairs with strong aligned waveform agreement (at least 0.96; no pair scores between 0.53 and 0.96). Among them is a Lion clip whose audio also appears under another uploader's ID.
  - **Suspected same session:** 3 pairs judged related by listening but sharing no audio (scores 0.01 to 0.04). File names or Freesound metadata support each: same uploader with consecutive or matching titles (THS04 and THS05 in one pack, uploaded the same day; cicada parts 1 and 2 with the same date and time in their titles; the same title under IDs 79588 and 179588).
  - **Flagged by the waveform screen:** 11 unheard pairs scoring 0.15 to 0.53.
  - **No waveform match detected (not heard):** 69 pairs.
- **Result.** Seven pairs showed strong aligned waveform agreement, three were judged possible session relationships by listening, and eleven additional pairs were flagged by a permissive waveform rule. All 21 relationships were retained for precautionary grouping or exclusion. This changes the training partitions and the bootstrap clusters, so it is not automatically neutral.
- **ESC-50 exclusions are by source recording.** Four of the 21 pairs link an FSC22 clip to an ESC-50 clip. Every ESC-50 fragment of those three source recordings (Freesound 119120, 119647 and 145774) is removed: 10 clips, leaving 433 (337 full band).
  - Firework is affected most: 15 of its 24 ESC-50 clips remain.
  - Freesound metadata argues against shared audio for these four flags. Each links different uploaders and upload years. One FSC22 recording was made in 2021/22, ten years after the ESC-50 sources were uploaded, so its two flags probably come from aligned bangs.
  - Two of the sources, 119120 and 119647, come from an uploader whose numbered fireworks series also supplies FSC22 clips (IDs 119648 and 119649). That is a possible session link across the datasets.
- **Limitation.** Checking the 100 most similar CLAP pairs cannot establish that all duplicates or session relationships have been found.
- The rule is applied by `neardup-final`; per-pair evidence is in `results/01_meta/near_dup_final.csv`.

**Reference audio.** Each clip is converted to mono by averaging its channels, except 12 stereo clips whose channels partly cancel (averaging loses more than 6 dB), for which the louder channel is used. Clips are resampled to 44.1 kHz, kept at 5 s (every clip is exactly 5 s) and stored as 16-bit audio at their original recorded level. Levels are not normalised: they reflect how each uploader set the gain, which matters for the 8-bit setting (Section 5.7).

### 5.2 Dataset audit (pitfalls)

Two checks show why the exclusions and the grouped split matter. Both are reported as observations about FSC22, not as general estimates.

**Sample-rate shortcut: does the file format predict the label?** A one-line rule, "a stored sample rate of 24 kHz or less means Handsaw or Chainsaw", applied to all 2,025 clips:

| | Predicted Handsaw or Chainsaw | Predicted other |
|---|---|---|
| Handsaw or Chainsaw (150 clips) | 135 | 15 |
| Other classes (1,875 clips) | 12 | 1,863 |

Sensitivity 0.900, specificity 0.994, balanced accuracy 0.947. Plain accuracy is misleading here: always answering "other" already scores 0.926, with a balanced accuracy of 0.500.

**Sample-rate shortcut: does a trained model use it?** The CNN is trained on all 26 classes (Axe and WoodChop merged, 2,024 clips after removing the duplicate, all converted to 44.1 kHz) with grouped folds, twice: once at native bandwidth, and once with every clip low-pass filtered at 12 kHz, which removes the cue but keeps the classes. In addition, the native model is tested on the clips of the other 24 classes after low-pass filtering at 12 kHz; if many of them are then labelled Handsaw or Chainsaw, the model relies on bandwidth. For each comparison, report the Handsaw or Chainsaw versus other confusion matrix, sensitivity, specificity and balanced accuracy. The filtering test is the more direct evidence, because training on filtered audio also removes genuine high-frequency information.

**Recording leakage.** CLAP with logistic regression on the 24-class reference set, evaluated with 10 random stratified five-fold splits and 10 recording-grouped five-fold splits (different seeds). Report macro-F1 for each split type (mean and range) and the observed difference. This describes how much recording reuse can raise scores on this dataset; it is not a precise causal estimate.

### 5.3 Recording settings

Each setting is applied separately to the reference audio. Storage is the nominal audio payload for mono, continuous recording in decimal units, excluding container and file-system overhead.

| Setting | Type | MB per hour | GB per day | Days on a 32 GB card |
|---|---|---|---|---|
| 44.1 kHz, 16-bit (reference) | Uncompressed | 317.5 | 7.62 | 4.2 |
| 32 kHz, 16-bit | Lower sample rate | 230.4 | 5.53 | 5.8 |
| 16 kHz, 16-bit | Lower sample rate | 115.2 | 2.76 | 11.6 |
| 8 kHz, 16-bit | Lower sample rate | 57.6 | 1.38 | 23.1 |
| 44.1 kHz, 8-bit | Lower bit depth | 158.8 | 3.81 | 8.4 |
| MP3 128 kbps | Lossy compression | 57.6 | 1.38 | 23.1 |
| MP3 64 kbps | Lossy compression | 28.8 | 0.69 | 46.3 |
| MP3 32 kbps | Lossy compression | 14.4 | 0.35 | 92.6 |
| Opus 128 kbps | Lossy compression | 57.6 | 1.38 | 23.1 |
| Opus 64 kbps | Lossy compression | 28.8 | 0.69 | 46.3 |
| Opus 32 kbps | Lossy compression | 14.4 | 0.35 | 92.6 |
| FLAC | Lossless compression | measured | measured | measured |

FLAC changes file size only; recognition is identical to the reference by construction, so it is reported as a storage baseline.

**Implementation.** Resampling with soxr (very high quality). MP3 with ffmpeg and libmp3lame at constant bitrate, encoder defaults. Opus with ffmpeg and libopus at constant bitrate (`-vbr off`, `-application audio`). MP3 and Opus are decoded to 32-bit floating point, so decoded peaks above full scale are kept rather than clipped (171 reference clips already contain clipping, mostly impulsive sounds such as Firework, Chop and Gunshot). 8-bit with triangular (TPDF) dither at the clip's recorded level. Every reduced clip is decoded back to 44.1 kHz, 5 s, so models receive the same format and only the audio content differs. Software versions are recorded.

### 5.4 Classification models

| Model | How it works | Highest frequency it can use |
|---|---|---|
| CNN on spectrograms | ResNet-18 (ImageNet start) trained on log-mel spectrograms at 44.1 kHz (128 mel bands, 46 ms window, 10 ms hop) | 22.05 kHz |
| Pretrained model + classifier | Frozen CLAP audio embedding (512 values per clip; checkpoint `630k-audioset-best.pt` from the `laion_clap` package) with a logistic-regression classifier | 14 kHz: CLAP takes 48 kHz input and keeps 64 mel bands from 50 Hz to 14 kHz |

**CLAP details.** Clips are resampled from 44.1 to 48 kHz for CLAP. CLAP's input window is 10 s; the package's default handling of 5 s clips is used and recorded, together with the package and dependency versions. Audio is passed to CLAP as 32-bit floating point. The package's default path first rounds audio to 16-bit integers, which clips anything above full scale; decoded MP3 and Opus audio can exceed full scale, so this step is bypassed. A check on representative clips before any embedding is kept confirms this with the installed package. The default non-fusion checkpoint is used because the names of the newer checkpoints report ESC-50 accuracy, and ESC-50 is our external check. CLAP's training data (LAION-Audio-630K) includes audio collected from Freesound, the source of both FSC22 and ESC-50, so CLAP may have heard some of these recordings during pretraining. Its absolute scores may therefore be optimistic; the study's outcome is the change against CLAP's own reference, which this affects less.

**Training and tuning, grouped at every level.** CNN: Adam, learning rate 1e-3, batch 32, 60 epochs, no data augmentation; checkpoint selection: all 60 epochs are trained and the epoch with the highest macro-F1 is kept, judged on a validation split taken from the training folds by original recording (one inner stratified grouped fold, about 20% of training recordings). Logistic regression: regularisation strength C chosen by stratified grouped cross-validation within the training folds, from 0.00001 to 100 in factors of ten (grid extended by amendment, see the change list). Scenario B models are tuned the same way on reduced audio. Final models for ESC-50 (Section 5.8) use settings fixed from FSC22 only.

### 5.5 Two deployment scenarios

- **Scenario A, existing model meets a cheaper recorder.** Train on reference audio; test on reduced audio.
- **Scenario B, model built for the cheaper recorder.** Train and test on the same reduced audio.

Every reduced setting is compared with the same model's result on the same reference test clips.

### 5.6 Evaluation

- **Split.** Five-fold cross-validation, stratified by class and grouped by original recording (seed 42), so clips cut from one recording never appear in both training and test. The same folds are used for every setting and model. Every class appears in every test fold.
- **Metrics.** The primary metric is group macro-F1: the mean F1 of the classes in a group, computed from the full 24-class predictions. Overall 24-class macro-F1 and accuracy are secondary.
- **Change.** Each clip receives one out-of-fold prediction per model, scenario and setting. Δ is group macro-F1 with the reduced setting minus group macro-F1 with the reference, on the same pooled clips.
- **Confidence.** Paired bootstrap over original recordings, 100,000 resamples (10,000 before the numerical refinement in the change list). Each resample draws recordings with replacement, keeps all their clips, and recomputes F1 for the reference and the reduced setting on the same draw.
- **Comparison family.** For each combination of model (2), scenario (2) and sound group (3), the ten settings form one comparison family (12 families). Bounds are Bonferroni-adjusted within each family: the 0.5th and 99.5th percentiles of the bootstrap Δ (one-sided 99.5% each).
- **Verdicts** (margin 0.02 of group macro-F1):
  - *Acceptable*: the lower bound is above −0.02.
  - *Too much loss*: the upper bound is below −0.02.
  - *Not established*: the interval contains −0.02. The data cannot show that the setting is acceptable; this does not show that its loss is too large.
- **Combined verdict.** "Acceptable for all three groups" requires all three group verdicts to be acceptable. No further adjustment is needed, because the combined claim fails if any part fails. It may be "none".
- **What the bounds support.** Within each family, the bounds keep the chance of wrongly declaring any setting acceptable at or below 5%. A setting can therefore be chosen from the table while controlling false non-inferiority declarations within the prespecified comparison family. The bounds do not make the chosen setting's point estimate unbiased; its estimated Δ may be optimistic.
- **Training variability.** The intervals come from fixed out-of-fold predictions and do not capture all training variability (random initialisation, training order). To show its size, the CNN reference is trained with two additional seeds, and the spread of group macro-F1 across the three seeds is reported next to the margin.
- **Sensitivity.** Verdicts are repeated without the 92 band-limited clips (Section 5.1).

### 5.7 Which recordings are fragile? (exploratory)

Two properties are measured on each reference clip:
- **High-frequency share**: the share of the clip's energy above 8 kHz (above 4 kHz for the 8 kHz setting). This describes the recording's spectrum; it is not the same as pitch.
- **Recorded level**: the RMS level in dBFS. It reflects the source, its distance and the uploader's gain setting, not the physical loudness of the source.

**Pre-check (done before any training).** Across the 24 classes the two properties are related: classes recorded at a lower level tend to have a larger high-frequency share (Spearman ρ = −0.67 across class medians, −0.42 across clips; Appendix D). A plot of one property against one setting could therefore reflect the other property. Both properties are used in every analysis.

- **Class level (descriptive).** For Scenario A, plot each class's change in recall at 16 kHz and at 8-bit against both class medians (a 2 × 2 panel, Figure 3) and report the four Spearman correlations. The expected crossover: high-frequency share goes with the 16 kHz loss but not the 8-bit loss, and recorded level goes with the 8-bit loss but not the 16 kHz loss.
- **Clip level.** Only clips that the same model classified correctly with reference audio are used. The outcome is whether the clip becomes misclassified under the reduced setting (Scenario A). A lightly penalised logistic regression (C = 1) uses both properties and class indicators. High-frequency share is taken on a log scale. Both properties are centred within each class, then divided by their pooled within-class standard deviation. Class indicators alone would not ensure a purely within-class association, because the penalty shrinks them; centring removes the between-class differences from the properties. Fits with C = 0.1, 10 and 100, and without centring, are reported as a check. Intervals come from a bootstrap over original recordings (2,000 resamples), because clips from one recording are not independent. It is fitted for the 16 kHz, 8 kHz and 8-bit settings and both models.
- **Wording.** Results are reported as associations; this design cannot show that a property causes a loss.

**8-bit at best-case gain (supplementary, Scenario A).** Each clip is scaled so its peak reaches full scale, quantised to 8 bits with dither, and scaled back to its original level. This mimics a recorder whose gain is set as high as possible. If most of the 8-bit loss disappears, the loss comes from low recording levels rather than from 8 bits as such. It has the same storage as 8-bit and is reported beside it, outside the comparison family.

**Expectations recorded before the experiment** (class medians, Appendix D):
- 32 kHz removes at most 0.25% of the energy in any class, so it should be safe everywhere. For CLAP, which ignores everything above 14 kHz, it should change almost nothing.
- 16 kHz removes at least 1% of the energy in 9 classes, most in Fire (14%), Footsteps (6%) and Clapping (3%). The CNN, which sees the full band, should lose more than CLAP.
- 8 kHz removes 68% of the energy in Insect (cricket calls lie mostly between 4 and 8 kHz), 35% in Fire and about 13% in Footsteps and Clapping.
- 8-bit with dither adds noise at about −48 dBFS. 308 clips (17%) are recorded below −40 dBFS and 102 (5.5%) below −48 dBFS. The classes most affected should be Silence (68% of its clips below −40 dBFS), Wind (47%) and WaterDrops (43%).
- Energy shares understate what a log-scaled spectrogram shows, so these expectations concern which classes lose, not by how much.

### 5.8 External check on ESC-50

ESC-50 [Piczak, 2015] has 13 classes that match retained FSC22 classes (ESC-50 crickets is matched to FSC22 Insect, which mostly contains cricket and cicada choruses). Clips from recordings that also appear in FSC22 are removed (77 clips), leaving 443. The primary set keeps the 347 clips that are full band under the same rule as FSC22 (animal 59, environmental 158, human activity 130; Appendix B); all 443 are used as a sensitivity check.

- **Models.** Final models are trained on all 1,860 FSC22 clips (reference audio for Scenario A; each reduced setting for Scenario B), with the regularisation strength and the number of CNN epochs fixed from the FSC22 cross-validation (median over the five folds). ESC-50 is never used to choose anything.
- **Predictions.** Restricted to the 13 matching classes (the highest-scoring of the 13). The FSC22 comparison uses the same restriction: out-of-fold predictions for FSC22 clips of the same 13 classes, restricted to the same 13 classes, so both numbers answer the same 13-way question.
- **Expectations recorded before the experiment.** ESC-50 differs from FSC22 in ways that should shrink some losses (Appendix D). Several classes are recorded much louder (Wind by 18 dB, Rain by 11 dB, Clapping by 9 dB), and only 1 clip is below the 8-bit noise level (102 in FSC22). Fire, Footsteps and Clapping have one third to one seventh of FSC22's high-frequency share. Smaller ESC-50 losses at 8-bit and 16 kHz are therefore expected and do not by themselves count as a failure to replicate.
- **Question asked.** Whether the direction of Δ and the ranking of settings hold. The check is descriptive.

---

## Appendix A. Per-class counts (reference set)

| Group | Class | Clips | Original recordings |
|---|---|---|---|
| Animal | BirdChirping | 75 | 11 |
| Animal | Frog | 73 | 70 |
| Animal | Insect | 75 | 74 |
| Animal | Lion | 75 | 37 |
| Animal | Squirrel | 73 | 52 |
| Animal | WingFlaping | 75 | 59 |
| Animal | WolfHowl | 75 | 22 |
| Environmental | Fire | 75 | 14 |
| Environmental | Rain | 75 | 74 |
| Environmental | Silence | 75 | 13 |
| Environmental | Thunderstorm | 75 | 67 |
| Environmental | WaterDrops | 75 | 28 |
| Environmental | Wind | 75 | 29 |
| Human activity | Chop (Axe + WoodChop) | 149 | 97 |
| Human activity | Clapping | 75 | 51 |
| Human activity | Firework | 71 | 71 |
| Human activity | Footsteps | 75 | 75 |
| Human activity | Generator | 75 | 73 |
| Human activity | Gunshot | 75 | 75 |
| Human activity | Helicopter | 74 | 60 |
| Human activity | Speaking | 74 | 74 |
| Human activity | TreeFalling | 75 | 48 |
| Human activity | VehicleEngine | 74 | 60 |
| Human activity | Whistling | 72 | 59 |

## Appendix B. ESC-50 external check set

| ESC-50 class | FSC22 class | Group | Retained clips | Full band (primary set) |
|---|---|---|---|---|
| chirping_birds | BirdChirping | Animal | 40 | 24 |
| crickets | Insect | Animal | 38 | 23 |
| frog | Frog | Animal | 16 | 12 |
| crackling_fire | Fire | Environmental | 39 | 38 |
| rain | Rain | Environmental | 38 | 25 |
| thunderstorm | Thunderstorm | Environmental | 40 | 38 |
| water_drops | WaterDrops | Environmental | 40 | 37 |
| wind | Wind | Environmental | 38 | 20 |
| clapping | Clapping | Human activity | 38 | 35 |
| engine | VehicleEngine | Human activity | 40 | 32 |
| fireworks | Firework | Human activity | 24 | 24 |
| footsteps | Footsteps | Human activity | 29 | 28 |
| helicopter | Helicopter | Human activity | 23 | 11 |
| **Total** | | | **443** | **347** |

"Retained" excludes 77 clips from recordings that also appear in FSC22. "Full band" applies the FSC22 band-limiting rule (Section 5.1), including the inspection of edges below 16 kHz (7 tonal false alarms). Of the 96 retained clips that are not full band, 92 have an edge at 14.5-19.5 kHz typical of earlier MP3 encoding; ESC-50's maintainers warn that some classes were band-limited before release.

## Appendix D. Pre-experiment data checks (31 October 2026, before any training)

**Whole reference set (1,860 clips).** Every clip is exactly 5.00 s; 1,857 are 16-bit and 3 are 32-bit. 20 clips have more than 0.5 s of digital silence at the edges. 171 clips (9%) contain clipping (at least 10 samples at full scale). Of 1,558 multichannel clips, 12 lose more than 6 dB when channels are averaged. 308 clips (17%) are recorded below −40 dBFS and 102 (5.5%) below −48 dBFS, the noise level of dithered 8-bit audio. Spearman correlation between high-frequency share and recorded level: above 8 kHz, ρ = −0.67 across class medians and −0.42 across clips; above 4 kHz, −0.63 and −0.37.

**Per class (FSC22 reference set; medians unless stated).**

| Group | Class | Clips | Level (dBFS) | % clips below −40 dBFS | % energy above 4 kHz | above 8 kHz | above 16 kHz | Band-limited clips |
|---|---|---|---|---|---|---|---|---|
| Animal | BirdChirping | 75 | −32.2 | 27 | 5.0 | 0.20 | 0.018 | 1 |
| Animal | Frog | 73 | −28.7 | 7 | 0.5 | 0.03 | 0.001 | 1 |
| Animal | Insect | 75 | −35.1 | 31 | 68.2 | 2.37 | 0.095 | 4 |
| Animal | Lion | 75 | −23.1 | 0 | 0.0 | 0.00 | 0.000 | 7 |
| Animal | Squirrel | 73 | −33.8 | 23 | 8.2 | 0.75 | 0.018 | 11 |
| Animal | WingFlaping | 75 | −34.9 | 28 | 4.4 | 0.87 | 0.053 | 4 |
| Animal | WolfHowl | 75 | −26.8 | 7 | 0.0 | 0.00 | 0.000 | 0 |
| Environmental | Fire | 75 | −33.8 | 19 | 35.0 | 14.48 | 0.243 | 0 |
| Environmental | Rain | 75 | −32.7 | 20 | 6.1 | 2.25 | 0.059 | 7 |
| Environmental | Silence | 75 | −43.3 | 68 | 1.4 | 0.72 | 0.082 | 1 |
| Environmental | Thunderstorm | 75 | −19.5 | 0 | 0.1 | 0.00 | 0.000 | 3 |
| Environmental | WaterDrops | 75 | −38.8 | 43 | 9.1 | 2.49 | 0.109 | 3 |
| Environmental | Wind | 75 | −37.9 | 47 | 3.3 | 1.03 | 0.068 | 0 |
| Human activity | Chop | 149 | −33.0 | 15 | 5.2 | 1.44 | 0.030 | 7 |
| Human activity | Clapping | 75 | −30.0 | 16 | 12.5 | 3.22 | 0.082 | 3 |
| Human activity | Firework | 71 | −26.0 | 3 | 0.3 | 0.03 | 0.002 | 1 |
| Human activity | Footsteps | 75 | −35.1 | 17 | 13.4 | 6.23 | 0.063 | 12 |
| Human activity | Generator | 75 | −18.8 | 3 | 1.5 | 0.09 | 0.001 | 3 |
| Human activity | Gunshot | 75 | −22.7 | 8 | 4.1 | 0.78 | 0.027 | 4 |
| Human activity | Helicopter | 74 | −22.1 | 3 | 0.0 | 0.00 | 0.000 | 3 |
| Human activity | Speaking | 74 | −25.8 | 5 | 0.7 | 0.10 | 0.002 | 4 |
| Human activity | TreeFalling | 75 | −24.6 | 0 | 6.0 | 1.08 | 0.009 | 7 |
| Human activity | VehicleEngine | 74 | −19.8 | 1 | 0.4 | 0.08 | 0.002 | 5 |
| Human activity | Whistling | 72 | −22.0 | 7 | 0.0 | 0.01 | 0.000 | 1 |

**ESC-50 compared with FSC22 (13 shared classes, retained clips; medians).** ESC-50 has 40 of 443 clips (9%) below −40 dBFS and 1 below −48 dBFS; 76 (17%) contain clipping; 15 have more than 2.5 s of digital silence (mostly WaterDrops, Footsteps, Clapping and VehicleEngine).

| Class | Level FSC22 (dBFS) | Level ESC-50 (dBFS) | % energy above 8 kHz, FSC22 | % energy above 8 kHz, ESC-50 |
|---|---|---|---|---|
| BirdChirping | −32.2 | −30.4 | 0.20 | 0.24 |
| Clapping | −30.0 | −21.0 | 3.22 | 0.64 |
| Fire | −33.8 | −31.0 | 14.48 | 5.08 |
| Firework | −26.0 | −31.7 | 0.03 | 0.06 |
| Footsteps | −35.1 | −32.5 | 6.23 | 0.91 |
| Frog | −28.7 | −24.7 | 0.03 | 0.04 |
| Helicopter | −22.1 | −16.3 | 0.00 | 0.01 |
| Insect | −35.1 | −30.9 | 2.37 | 2.00 |
| Rain | −32.7 | −21.6 | 2.25 | 5.75 |
| Thunderstorm | −19.5 | −20.5 | 0.00 | 0.00 |
| VehicleEngine | −19.8 | −20.1 | 0.08 | 0.15 |
| WaterDrops | −38.8 | −38.8 | 2.49 | 1.30 |
| Wind | −37.9 | −19.9 | 1.03 | 0.01 |

The scripts are in `precheck/` (`data_checks.py`, `bandwidth_audit.py`, `bandwidth_final.py`, `flagged_spectra.py`, `shortcut_rule.py`, `protocol_counts.py`). Their outputs are in `results/00_precheck/` and listed in `results/INDEX.csv`: per-clip CSV files, the sample-rate rule tables, and the spectrum sheets used for the band-limiting inspection (`flagged_FSC22_1.png` to `flagged_FSC22_4.png` and `flagged_ESC-50_1.png`).
