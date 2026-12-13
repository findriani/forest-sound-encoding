# Tables generated from ../results (do not edit by hand; rerun make_tables.py)

Table 1 (closest studies) is written by hand in manuscript.md. Tables S1 to S3 are printed in supplementary_material.md.

## Table 2. Dataset by sound group

| Sound group | Classes | Clips | Original recordings |
|---|---|---|---|
| Animal | BirdChirping, Frog, Insect, Lion, Squirrel, WingFlaping, WolfHowl | 521 | 325 |
| Environmental | Fire, Rain, Silence, Thunderstorm, WaterDrops, Wind | 450 | 224 |
| Human activity | Chop, Clapping, Firework, Footsteps, Generator, Gunshot, Helicopter, Speaking, TreeFalling, VehicleEngine, Whistling | 889 | 741 |
| Total | 24 classes | 1,860 | 1,290 |

## Table 3. Storage decision table, storage columns (mean file size of the 1,860 five-second clips scaled to one hour; baseline: FLAC reference; the verdict columns are in ../results/06_metrics/storage_decision_table.csv)

| Setting | File format | Storage, MB per hour | Size relative to reference |
|---|---|---:|---:|
| **44.1 kHz, 16-bit (reference)** | **FLAC** | **144.5** | **100.0%** |
| 32 kHz, 16-bit | FLAC | 112.6 | 77.9% |
| 16 kHz, 16-bit | FLAC | 65.1 | 45.0% |
| 8 kHz, 16-bit | FLAC | 37.9 | 26.2% |
| 44.1 kHz, 8-bit | WAV | 158.8 | 109.9% |
| MP3 128 kbps | MP3 | 58.4 | 40.4% |
| MP3 64 kbps | MP3 | 29.2 | 20.2% |
| MP3 32 kbps | MP3 | 14.7 | 10.2% |
| Opus 128 kbps | Opus | 58.4 | 40.4% |
| Opus 64 kbps | Opus | 29.3 | 20.3% |
| Opus 32 kbps | Opus | 14.9 | 10.3% |

## Verdicts per sound group behind Figure 3 (not printed in the manuscript; animal, environmental, human activity): ✓ acceptable, ○ not established, ✗ too much loss

| Setting | MB per hour | CLAP, Scenario A | CLAP, Scenario B | CNN, Scenario A | CNN, Scenario B |
|---|---:|---|---|---|---|
| 32 kHz, 16-bit | 112.6 | ✓ ✓ ✓ | ✓ ✓ ✓ | ✗ ✗ ✗ | ○ ○ ○ |
| 16 kHz, 16-bit | 65.1 | ○ ○ ○ | ○ ○ ○ | ✗ ✗ ✗ | ○ ○ ○ |
| 8 kHz, 16-bit | 37.9 | ○ ✗ ○ | ○ ○ ○ | ✗ ✗ ✗ | ○ ○ ○ |
| 44.1 kHz, 8-bit | 158.8 | ○ ✗ ○ | ○ ○ ○ | ✗ ✗ ✗ | ○ ○ ○ |
| MP3 128 kbps | 58.4 | ○ ○ ✓ | ○ ○ ✓ | ✗ ✗ ✗ | ○ ○ ○ |
| MP3 64 kbps | 29.2 | ○ ○ ○ | ○ ○ ✓ | ✗ ✗ ✗ | ○ ○ ○ |
| MP3 32 kbps | 14.7 | ○ ○ ○ | ○ ○ ○ | ✗ ✗ ✗ | ○ ○ ○ |
| Opus 128 kbps | 58.4 | ✓ ✓ ✓ | ✓ ○ ✓ | ✗ ✗ ✗ | ○ ○ ○ |
| Opus 64 kbps | 29.3 | ○ ✓ ✓ | ○ ✓ ✓ | ✗ ✗ ✗ | ○ ○ ○ |
| Opus 32 kbps | 14.9 | ○ ○ ○ | ○ ○ ○ | ✗ ✗ ✗ | ○ ○ ○ |

## Table 4. Band-exchange test at 32 kHz (seed-1 reference CNN, five folds, 1,860 clips)

| CNN input | Macro-F1 |
|---|---:|
| Reference | 0.634 |
| 32 kHz | 0.446 |
| Reference with 32 kHz upper bands | 0.445 |
| 32 kHz with reference upper bands | 0.634 |

## Table S1. ESC-50 external check, macro-F1 over the 13 shared classes. Panel A: primary set (337 full-band clips)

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

## Table S1, panel B: all 433 clips (sensitivity check)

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

## Table S2. Band-exchange test at 32 kHz with Lion predictions and agreement (seed-1 reference CNN, five folds, 1,860 clips)

| Spectrogram given to the reference CNN | Macro-F1 | Clips predicted as Lion | Same prediction as with reference input |
|---|---|---|---|
| Reference | 0.634 | 4.4% | 100.0% |
| 32 kHz | 0.446 | 17.6% | 58.0% |
| Reference, 13 highest bands from 32 kHz | 0.445 | 17.7% | 57.8% |
| 32 kHz, 13 highest bands from reference | 0.634 | 4.4% | 99.6% |

## Table S3. Dataset audit results (two panels)

A. Sample-rate shortcut

| Method and audio condition | Sensitivity | Specificity | Balanced accuracy |
|---|---:|---:|---:|
| Stored sample-rate rule | 0.900 | 0.994 | 0.947 |
| CNN trained and tested on native audio | 0.967 | 0.997 | 0.982 |
| CNN trained and tested on 12 kHz low-pass audio | 0.880 | 0.995 | 0.938 |

Native-trained CNN on 12 kHz low-pass versions of the other 24 classes: 817 of 1,874 clips (43.6%) labelled Handsaw or Chainsaw.

B. Recording reuse

| CLAP evaluation split | Mean macro-F1 |
|---|---:|
| Random | 0.913 |
| Grouped by recording group | 0.844 |
| **Observed difference** | **0.069** |

Ranges across the 10 split assignments: 0.908 to 0.918 (random) and 0.838 to 0.849 (grouped).
