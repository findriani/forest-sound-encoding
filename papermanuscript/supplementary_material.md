# Supplementary material

Supplementary figures and tables for the paper "Evaluating audio encoding settings for low-cost forest sound classification". The tables are generated from `../results` by `make_tables.py`, and Figures S1 and S2 are drawn by `redraw_manuscript_figures.py`.

## Supplementary figures

![Figure S1](../results/figures/fig3_fragility_clap.png)

**Figure S1.** CLAP with logistic regression, Scenario A: change in class recall at 16 kHz (top) and at 8-bit (bottom) against class medians of energy share above 8 kHz (left, log scale) and recorded level (right). Each point is one class; colour and marker identify the sound group. Labels are displaced for readability. Correlations are exploratory and unadjusted. All plotted data are provided in `results/figures/fig3_fragility_clap.csv`.

![Figure S2](../results/figures/fig3_fragility_cnn.png)

**Figure S2.** CNN, Scenario A: change in class recall at 16 kHz (top) and at 8-bit (bottom) against class medians of energy share above 8 kHz (left, log scale) and recorded level (right). Each point is one class; colour and marker identify the sound group. Labels are displaced for readability. Correlations are exploratory and unadjusted. All plotted data are provided in `results/figures/fig3_fragility_cnn.csv`.

![Figure S3](../results/figures/figS3_clip_coefficients.png)

**Figure S3.** Clip-level regression coefficients of Equation 5 in Scenario A, with 95% recording-bootstrap intervals for recorded level (a) and high-frequency share (b). Open markers: CLAP was not fitted at 32 kHz and Opus 128 kbps, where 0 and 1 previously correct clips became misclassified. All plotted data are provided in `results/figures/figS3_clip_coefficients.csv`.

## Supplementary tables

**Table S1.** ESC-50 external check, macro-F1 over the 13 classes shared with FSC22

*A. Primary set, 337 full-band clips*

| Setting | CLAP, Scenario A | CLAP, Scenario B | CNN, Scenario A | CNN, Scenario B |
|---|---|---|---|---|
| 44.1 kHz, 16-bit (reference) | 0.927 | 0.927 | 0.580 | 0.580 |
| 32 kHz, 16-bit | 0.929 | 0.929 | 0.511 | 0.591 |
| 16 kHz, 16-bit | 0.914 | 0.925 | 0.367 | 0.578 |
| 8 kHz, 16-bit | 0.862 | 0.878 | 0.335 | 0.539 |
| 44.1 kHz, 8-bit | 0.921 | 0.890 | 0.547 | 0.623 |
| MP3 128 kbps | 0.926 | 0.940 | 0.477 | 0.580 |
| MP3 64 kbps | 0.928 | 0.926 | 0.529 | 0.625 |
| MP3 32 kbps | 0.894 | 0.910 | 0.363 | 0.606 |
| Opus 128 kbps | 0.929 | 0.941 | 0.508 | 0.497 |
| Opus 64 kbps | 0.926 | 0.937 | 0.500 | 0.562 |
| Opus 32 kbps | 0.918 | 0.924 | 0.522 | 0.490 |

*B. Sensitivity check, all 433 clips*

| Setting | CLAP, Scenario A | CLAP, Scenario B | CNN, Scenario A | CNN, Scenario B |
|---|---|---|---|---|
| 44.1 kHz, 16-bit (reference) | 0.924 | 0.924 | 0.554 | 0.554 |
| 32 kHz, 16-bit | 0.924 | 0.926 | 0.487 | 0.575 |
| 16 kHz, 16-bit | 0.910 | 0.908 | 0.370 | 0.554 |
| 8 kHz, 16-bit | 0.858 | 0.862 | 0.321 | 0.521 |
| 44.1 kHz, 8-bit | 0.924 | 0.881 | 0.528 | 0.615 |
| MP3 128 kbps | 0.918 | 0.926 | 0.452 | 0.565 |
| MP3 64 kbps | 0.925 | 0.916 | 0.494 | 0.618 |
| MP3 32 kbps | 0.895 | 0.907 | 0.355 | 0.596 |
| Opus 128 kbps | 0.927 | 0.933 | 0.490 | 0.483 |
| Opus 64 kbps | 0.924 | 0.930 | 0.474 | 0.565 |
| Opus 32 kbps | 0.919 | 0.919 | 0.481 | 0.483 |

*Final models were trained on all 1,860 FSC22 clips; ESC-50 was not used for training or tuning, and no confidence bounds were computed. The reference row is the same in both scenarios. On FSC22, the same 13 classes gave a reference macro-F1 of 0.901 for CLAP and 0.693 for the CNN.*

**Table S2.** Band-exchange test at 32 kHz, using the five saved reference CNN models (seed 1) on all 1,860 clips

| Spectrogram given to the reference CNN | Macro-F1 | Clips predicted as Lion | Same prediction as with reference input |
|---|---|---|---|
| Reference | 0.634 | 4.4% | 100.0% |
| 32 kHz | 0.446 | 17.6% | 58.0% |
| Reference, 13 highest bands from 32 kHz | 0.445 | 17.7% | 57.8% |
| 32 kHz, 13 highest bands from reference | 0.634 | 4.4% | 99.6% |

*The 13 highest bands are the upper bands of Table 4 (14.1 to 22.05 kHz). The last column is the share of clips whose predicted class equals the prediction for reference input.*

**Table S3.** Dataset audit results

*A. Sample-rate shortcut*

| Method and audio condition | Sensitivity | Specificity | Balanced accuracy |
|---|---:|---:|---:|
| Stored sample-rate rule | 0.900 | 0.994 | 0.947 |
| CNN trained and tested on native audio | 0.967 | 0.997 | 0.982 |
| CNN trained and tested on 12 kHz low-pass audio | 0.880 | 0.995 | 0.938 |

*Positive cases are clips of the combined Handsaw and Chainsaw classes. The rule was applied to all 2,025 FSC22 clips, and the CNNs were evaluated on the 2,024 clips of the 26-class task. When the native-trained CNN received 12 kHz low-pass versions of the other 24 classes, it labelled 817 of 1,874 clips (43.6%) as Handsaw or Chainsaw.*

*B. Recording reuse*

| CLAP evaluation split | Mean macro-F1 |
|---|---:|
| Random | 0.913 |
| Grouped by recording group | 0.844 |
| **Observed difference** | **0.069** |

*Each split strategy was evaluated with ten five-fold split assignments, using CLAP with logistic regression on 1,860 clips.*
