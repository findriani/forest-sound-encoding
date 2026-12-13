# Where each number in the paper comes from

Each row links a statement in the paper to the file that holds the number. All paths are under `results/` unless stated. "Protocol" means `docs/Research_Protocol_RESTI.md`. `results/RESULTS_NOTES.md` gives the context. Statements about other studies come from those studies and are cited in the paper.

| Statement in the paper | Source |
|---|---|
| 2,025 clips, 27 classes; exclusions (Handsaw, Chainsaw, 14 clips below 44.1 kHz, one duplicate); 1,860 clips, 1,290 recordings; group counts (Table 2) | `01_meta/folds.csv`, `01_meta/manifest.csv`; protocol 5.1 |
| 92 band-limited clips (4.9%) | `00_precheck/bandwidth_final.csv`; protocol 5.1 |
| Sample-rate rule: sensitivity 0.900, specificity 0.994, balanced accuracy 0.947 (combined Handsaw and Chainsaw group) | `00_precheck/shortcut_rule_metrics.csv` |
| 100 pairs checked; 21 kept (7 shared audio, 3 suspected same session, 11 waveform flag only; 17 FSC22-FSC22, 4 FSC22-ESC-50); 1,274 recording groups; 10 ESC-50 clips from 3 source recordings removed | `01_meta/near_dup_final.txt`, `near_dup_final.csv`; `RESULTS_NOTES.md` 4.2 |
| Table 3, Figures 2 and 3 (measured storage, FLAC baseline); in the text: uncompressed 317.5 MB per hour, Opus 128 nominal 57.6 MB per hour (81.9% less), days on a 32 GB card (4, 9 for FLAC, 23); FLAC 144.5 MB per hour (54.5% less than uncompressed); Opus 128 measured 58.4 MB per hour (59.6% less than FLAC); 8-bit WAV 158.8 MB per hour (109.9% of FLAC) | `02_audio/storage.csv` |
| Table 3, the sound groups that passed for each setting, classifier and scenario | `06_metrics/storage_decision_table.csv`, from `06_metrics/verdicts.csv` and `02_audio/storage.csv` |
| Figure 4 and the group confusion shares in the text (reference, 32 kHz and 8-bit; Scenario A; CNN seed 1 and CLAP) | `06_metrics/group_confusion.csv`, from `05_predictions/`; image `figures/fig_group_confusion.png` |
| Software versions (ffmpeg 8.1, soxr 1.1.0, PyTorch 2.5.1, laion_clap 1.1.7, scikit-learn 1.8.0) | `01_meta/software_versions_1b3299541d2f.txt` (cloud machine), `software_versions_DESKTOP-FQ00KQG.txt` (laptop) |
| CNN and CLAP settings (bands, window, optimiser, epochs, C grid) | `code/suarahutan/config.py`, `cnn.py`, `clap_lr.py`; protocol 5.4 |
| 100,000 bootstrap resamples, 12 families, Bonferroni 0.5/99.5 percentiles | `code/suarahutan/config.py`, `stats.py`; protocol 5.6 |
| Margin 0.02 = 2% to 4% of reference group scores (CLAP 0.761 to 0.905; CNN seed 1 0.544 to 0.711) | `06_metrics/verdicts.csv` (`f1_ref`) |
| Shortcut audit: 145 of 150, balanced accuracy 0.982; 817 of 1,874 (43.6%); 132 of 150, 0.938 | `03_audit/shortcut_cnn_summary.csv`, `shortcut_cnn_confusion.csv` |
| Leakage: 0.913 (0.908 to 0.918) vs 0.844 (0.838 to 0.849), observed gap 0.069 | `03_audit/leakage_clap_summary.csv`, `leakage_clap_splits.csv` |
| Reference scores: CLAP 0.838 (0.761, 0.808, 0.905); CNN 0.634, 0.661, 0.666 | `06_metrics/metrics_overall_fsc22.csv` |
| Verdicts (Figure 3; `figures/fig3_verdicts.csv` lists every tile), Δ values, bounds (−0.0203, −0.0206, CNN B −0.024 to −0.090); CLAP A at 8 kHz and 8-bit: environmental −0.100 and −0.084, animal and human −0.035 to −0.061; Opus 64 animal Δ +0.014 (A) and +0.005 (B); CLAP environmental at Opus 128: A Δ +0.0001, lower bound −0.0010; B Δ +0.003, lower bound −0.0212 | `06_metrics/verdicts.csv`, `verdicts_combined.csv` |
| 1 of 126 verdicts changes without band-limited clips | `06_metrics/verdicts_fullband_only.csv` |
| Lion 14% to 26% vs 4%; Rain 17% vs 5% (pooled over three seeds) | `05_predictions/predictions_fsc22_cnn.csv`; `RESULTS_NOTES.md` 4.4 |
| Lion clips have almost no energy above 8 kHz | protocol Appendix D (class median 0.00%) |
| Class median energy above 16 kHz at most 0.24% (Fire; share of Welch power above 20 Hz, `audio.spectrum_shares`); 133 of 1,860 clips above 1%; 2 Insect clips above 60% | protocol Appendix D; `02_audio/descriptors.csv` (`hf_16k`) joined to `01_meta/folds.csv`; `RESULTS_NOTES.md` 4.4 |
| Band-exchange diagnostic: 115 bands with upper filter edge at or below 15 kHz (highest 14.535 kHz; mean absolute difference 0.038 natural-log units = 0.17 dB), 9 bands with lower edge above 16 kHz (mean signed difference −9.64 natural-log units = −42 dB; 99.5% below the training first percentile); dB = natural-log units times 10/ln 10, 13 exchanged bands covering 14.1 to 22.05 kHz; 0.634 / 0.446 / 0.445 / 0.634 | `03_audit/cnn_band_diagnostic.txt`, `_bands.csv`, `_conditions.csv` |
| Per-class recall changes (Rain −0.31 etc.) | `07_fragility/class_level.csv` |
| Class-level Spearman correlations | `07_fragility/class_correlations.csv` |
| Clip-level 8-bit level effect (−0.69, −0.58, intervals), penalty check | `07_fragility/clip_level_coefficients.csv`, `clip_level_penalty_check.csv` |
| 8-bit at best-case gain: Δ −0.021 to −0.042 vs −0.048 to −0.084 | `06_metrics/verdicts.csv` (setting `pcm8_bestgain`) |
| Insect energy mostly between 4 and 8 kHz | protocol Appendix D and 5.7 |
| ESC-50: 433 clips, 337 full band (primary); Table S1 (panel A primary, panel B all 433); 0.927 / 0.901; 0.580 / 0.693; all 433: 0.924 / 0.554, Scenario A ranges | `08_esc50/esc50_13class_metrics.csv` (`subset` = `primary` or `all`) |
| RMS level below −48 dBFS: 1 of 433 ESC-50 clips (it is also in the 337 primary set), 102 of 1,860 FSC22 clips; measured 8-bit dither noise median −48.16 dBFS | `02_audio/descriptors.csv` (`rms_dbfs`) joined to `01_meta/manifest.csv`; `02_audio/qc_report.txt`; protocol Appendix D |
| Opus 128 kbps, CLAP: predictions that differ from the reference model, 0 of 450 environmental clips (8 of 1,860 overall) in Scenario A, 13 of 450 (29 of 1,860) in Scenario B | `05_predictions/predictions_fsc22_clap.csv` (scenario `reference` against `A` and `B`, test version `opus_128`) |
| ESC-50 in Section 3.1: CLAP A largest loss 0.033 apart from 8 kHz (0.862). The CNN Scenario B results are in Table S1 | `08_esc50/esc50_13class_metrics.csv` (`subset` = `primary`) |
| CLAP pretraining-data provenance | `RESULTS_NOTES.md` 4.7 |
| Model configuration in Sections 2.4 and 2.6 | `code/suarahutan/config.py` (N_FFT 2048, HOP 441, 128 mels, 0 to 22.05 kHz; CNN lr 0.001, batch 32, 60 epochs), `cnn.py`, `clap_lr.py` (StandardScaler then LogisticRegression, C grid 0.00001 to 100) |
| Table S3 (audit, panels A and B; ranges across split assignments) | `00_precheck/shortcut_rule_metrics.csv`, `03_audit/shortcut_cnn_summary.csv`, `03_audit/leakage_clap_summary.csv` |
| Table 4 (band-exchange test, macro-F1 only) and Table S2 (with Lion shares and agreement): 0.634, 0.446, 0.445, 0.634; Lion 4.4%, 17.6%, 17.7%, 4.4%; agreement 100%, 58.0%, 57.8%, 99.6% | `03_audit/cnn_band_diagnostic_conditions.csv` |
| Figure 5 and Section 3.4: misclassified share of previously correct clips by quarter of within-class level, Scenario A. CLAP 8-bit 20.3% (quietest) to 6.6% (loudest); other CLAP settings at most 12.4% (8 kHz, loudest); CLAP best-case gain 4.3% to 6.1%. CNN quietest quarter 55.9% at 16 kHz, 59.5% at MP3 32 kbps and at 8-bit; CNN 8-bit 59.5% to 31.8% (third quarter); quietest quarter highest for all ten CNN settings (not for best-case gain: 32.0% against 33.0%); loudest above third quarter for all 11 CNN settings; 393 to 394 CLAP and 305 to 306 CNN clips per quarter | `figures/fig4_level_quartiles.csv` (from `07_fragility/clip_level_data.csv`, quartiles of `level_z` per model and setting) |
| Equation 5 coefficients: level −0.69 (−0.88 to −0.48) CLAP, −0.58 (−0.75 to −0.43) CNN | `07_fragility/clip_level_coefficients.csv` |
| Figures 2, 3, 5, S1, S2 and S3 | `figures/fig2_worst_group.png` (+ `.csv`, from `06_metrics/verdicts.csv` and `02_audio/storage.csv`), `figures/fig3_verdicts.png` (+ `.csv`, from `06_metrics/verdicts.csv` and `02_audio/storage.csv`), `figures/fig4_level_quartiles.png` (+ `.csv`, from `07_fragility/clip_level_data.csv`), `figures/figS3_clip_coefficients.png` (+ `.csv`, from `07_fragility/clip_level_coefficients.csv`), `figures/fig3_fragility_clap.png` and `fig3_fragility_cnn.png` (+ `.csv`); all drawn by `papermanuscript/redraw_manuscript_figures.py` |
| Smaller clip-level associations (Figure S3; Section 3.4 gives only their maximum size, 0.34): CNN high-frequency coefficient −0.30 to −0.33 under Opus (robust to the penalty and centring checks), CLAP −0.34 at Opus 32 kbps, CNN level −0.16 (8 kHz) and −0.20 (MP3 32 kbps); 40 fitted intervals (CLAP not fitted at 32 kHz and Opus 128 kbps: 0 and 1 events) | `07_fragility/clip_level_coefficients.csv`, `clip_level_penalty_check.csv` |
