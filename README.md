# Evaluating audio encoding settings for low-cost forest sound classification

This repository holds the code, data and experiment results behind the paper of the same name. You can use it to check our numbers, rerun our experiments, or reuse our data in your own work.

**Authors:** Fatma Indriani, Mohammad Reza Faisal, Muhammad Itqan Mazdadi, Kunti Robiatul Mahmudah and Mera Kartika Delimayanti

## The question

Recorders placed in a forest can listen day and night for animals, weather and human activity such as illegal logging. The problem is that sound files are large. At a common setting (44.1 kHz, 16-bit, mono), one recorder writes about 318 MB per hour and fills a 32 GB memory card in about four days. Someone then has to walk into the forest to change the card.

A recorder can save space by storing less detail. It can use a lower sample rate or fewer bits, or it can compress the audio with a format such as MP3 or Opus. We asked how far this can go before computers become worse at recognising forest sounds.

## What we did

![Study workflow, from audio preparation through recording reduction to recognition and evaluation](docs/images/workflow.png)

We took 1,860 five-second clips of animal, environmental and human-activity sounds from a public dataset called FSC22. We made ten smaller versions of each clip, and then tested two common kinds of sound classifier:

- **CLAP with logistic regression.** A ready-trained audio model turns each clip into a list of 512 numbers, and a simple classifier learns from those numbers.
- **A convolutional neural network (CNN).** This network learns from spectrograms, which are pictures of sound.

We tested each classifier in two situations:

- **Scenario A, an existing model.** The model is trained on full-quality audio and then receives reduced audio. This happens when a model is reused with a cheaper recorder.
- **Scenario B, a matched model.** The model is trained and tested on the same reduced audio. This happens when a model is built for one recorder setting.

Before training any model, we fixed a rule. A setting is acceptable only if the data rule out a fall of more than 0.02 in the classifier's score (macro-F1) for all three sound groups. We also checked the results on a second dataset, ESC-50.

## What we found

The table shows each setting with a model trained on full-quality audio (Scenario A).

| Setting | Storage, MB per hour | Days on a 32 GB card | CLAP | CNN |
|---|---:|---:|---|---|
| Uncompressed, 44.1 kHz, 16-bit | 317.5 | 4 | Reference | Reference |
| Lossless FLAC, 44.1 kHz, 16-bit | 144.5 | 9 | Reference | Reference |
| 32 kHz, 16-bit | 112.6 | 12 | **Acceptable** | Too much loss |
| 16 kHz, 16-bit | 65.1 | 20 | Not established | Too much loss |
| 8 kHz, 16-bit | 37.9 | 35 | Too much loss | Too much loss |
| 44.1 kHz, 8-bit | 158.8 | 8 | Too much loss | Too much loss |
| MP3, 128 kbps | 58.4 | 23 | Not established | Too much loss |
| MP3, 64 kbps | 29.2 | 46 | Not established | Too much loss |
| MP3, 32 kbps | 14.7 | 91 | Not established | Too much loss |
| **Opus, 128 kbps** | **58.4** | **23** | **Acceptable** | Too much loss |
| Opus, 64 kbps | 29.3 | 45 | Not established | Too much loss |
| Opus, 32 kbps | 14.9 | 90 | Not established | Too much loss |

*Storage is the mean measured file size of our clips, scaled to one hour. Lower sample rates are stored as FLAC. Card days assume that the recorder writes the format directly. "Not established" means that the data cannot show the setting is acceptable, but they also do not show that its loss is too large.*

The main findings are:

1. **Opus at 128 kbps is a promising setting for the CLAP pipeline.** It passed for all three sound groups. It needs about 60% less storage than lossless FLAC and 82% less than uncompressed audio. A 32 GB card would last about 23 days, if the recorder can encode Opus itself.
2. **The answer depends on the classifier.** The CNN trained on full-quality audio lost 0.11 to 0.34 macro-F1 at every setting, even at 32 kHz. A test that exchanged parts of the spectrogram traced the 32 kHz loss to the 13 highest frequency bands. Training on the reduced audio brought its score close to the original, but the uncertainty bounds did not show that it stayed within the margin.
3. **Some sounds suffer more than others.** With CLAP, environmental sounds such as rain, wind and fire declined most at 8 kHz and at 8-bit. In both pipelines, quiet recordings were more likely to become misclassified after 8-bit conversion.
4. **The dataset contains two traps.** Saw sounds are mostly stored at a lower sample rate, and a trained CNN learned this cue. After low-pass filtering, it labelled 43.6% of the other clips as saws. Many clips also come from the same original recording, and random data splits scored 0.069 higher than splits that keep each recording together.
5. **A second dataset showed the same contrast.** On ESC-50, CLAP changed little at most settings, while the CNN lost performance at every setting.

**Limits of this work.** We simulated the reductions on clips downloaded from the internet, without real field recorders. FSC22 is a benchmark of varied public recordings, and it is not a survey of Indonesian forests. We did not measure the energy use of encoding on a device. The 0.02 margin is a benchmark tolerance and has not been validated as an acceptable loss for ecology.

## Check our results

There are three levels of checking. Level 1 is enough for most readers.

| Level | What it does | Time | What you need |
|---|---|---|---|
| **1. Quick check** | Rebuilds the tables and figures from saved results, and compares 65 main numbers with the paper | About 5 minutes, including installation | Any computer with Python |
| **2. Rerun the statistics** | Refits the CLAP classifiers from saved embeddings, then recomputes every score, bound and verdict | About 2 hours | A laptop, no GPU |
| **3. Full rerun** | Starts from the raw audio, makes every version, runs CLAP and trains all 86 CNN models | About 3 hours of cloud time, plus setup | Linux, an NVIDIA GPU and 60 GB of disk |

We paid about US$1.50 for the cloud time of Level 3 in November 2026. All commands write to a new folder called `reproduced/`, so the published results stay as they are.

### Level 1, the quick check

You need Python 3.11 or newer. On Windows, use `.venv\Scripts\activate` for the third line.

```bash
git clone https://github.com/findriani/forest-sound-encoding.git
cd forest-sound-encoding
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py quick
```

The last line of the output should read: `The tables, the plotted values and the main numbers all match the paper.` We tested this level on a clean copy of the repository in November 2026, on Windows 10 with Python 3.14.

### Level 2, the statistics

```bash
python reproduce.py classifiers
python reproduce.py statistics
```

Each command compares its new files with the published ones and reports `identical`, `same numbers` or `DIFFERENT` for each file. Our machine was a 4-core laptop, and the original runs took 13 minutes and about 1.5 hours.

The band-exchange test (Table 4) needs large inputs from the GitHub release:

```bash
pip install -r requirements-audio.txt
python reproduce.py get-extras
python reproduce.py band-test
```

### Level 3, the full rerun

Please follow the [full rerun guide](docs/full_rerun_guide.md). Audio processing and the CLAP classifiers should come out very close to ours, but they can change slightly with the version of the audio tools. CNN training on a GPU is not exactly repeatable, even with fixed random seeds. In our own check, two identical short runs gave the same answer on only about half of the clips after three training rounds. Expect CNN scores to differ by about the spread between our three seeds (0.03 macro-F1).

## Find a table or figure

The folder `results/figures/` holds each figure as an image together with a CSV file of the plotted values.

| In the paper | File |
|---|---|
| Figure 1, workflow | `docs/images/workflow.png` |
| Table 2, dataset | `results/01_meta/folds.csv` |
| Table 3, storage decision table | `results/06_metrics/storage_decision_table.csv`, from `code/storage_decision_table.py` |
| Figure 2, worst sound group per setting | `results/figures/fig2_worst_group.png` |
| Figure 3, all verdicts | `results/figures/fig3_verdicts.png`, from `results/06_metrics/verdicts.csv` |
| Table 4, band-exchange test | `results/03_audit/cnn_band_diagnostic_conditions.csv` |
| Figure 4, sound-group confusion matrices | `results/figures/fig_group_confusion.png`, from `results/06_metrics/group_confusion.csv` (`code/group_confusion.py`, then `papermanuscript/draw_group_confusion.py`) |
| Figure 5, effect of recording level | `results/figures/fig4_level_quartiles.png` (the file name keeps an earlier figure number) |
| Supplementary figures and tables | [`papermanuscript/supplementary_material.md`](papermanuscript/supplementary_material.md) |
| Any other number | [`docs/paper_to_files.md`](docs/paper_to_files.md) lists the file behind each statement |

## What is in this repository

```text
reproduce.py        One command for every check above
results/            Every result: scores, verdicts, predictions, logs of decisions, figures
artifacts/emb/      CLAP embeddings of every clip in every version
code/               The pipeline: audio processing, CLAP, CNN training, statistics
precheck/           Scripts for the data checks made before any training
papermanuscript/    Scripts for the tables and figures, and the supplementary material
data/               Instructions for getting the source audio
docs/               Analysis plan, compute workflow, full rerun guide, map of numbers to files
logs/               Logs of the original runs, including all 86 CNN trainings
```

Each main folder has its own guide. The best place to start with the results is [`results/README.md`](results/README.md).

## The data

| Data | Where to find it | Licence |
|---|---|---|
| FSC22 audio, 1.3 GB | Download from [Kaggle](https://www.kaggle.com/datasets/irmiot22/fsc22-dataset), then check it with `python reproduce.py get-data`. See [`data/README.md`](data/README.md) | CC BY-NC-SA 4.0 |
| ESC-50 audio, 0.6 GB | `python reproduce.py get-data` | CC BY-NC 3.0 |
| Splits, near-duplicate decisions, clip lists | `results/01_meta/` | CC BY 4.0 |
| CLAP embeddings, 27,193 clip versions | `artifacts/emb/` | CC BY-NC-SA 4.0, ESC-50 parts CC BY-NC 3.0 |
| Every prediction, with all class probabilities | `results/05_predictions/` | CC BY-NC-SA 4.0, ESC-50 parts CC BY-NC 3.0 |
| Five reference CNN models and their test inputs | GitHub release, `python reproduce.py get-extras` | CC BY-NC-SA 4.0 |
| Earlier versions of results that were redone | GitHub release, `python reproduce.py get-extras` | Same as the current file of that kind |

These licences come from Creative Commons. All of them let you reuse the files if you give credit. NC means non-commercial use only, and SA means that you share your adapted versions under the same licence.

Git does not hold the other 81 CNN models, the spectrograms of the other settings or the reduced audio files. The Level 3 pipeline makes them again.

## Words used here

| Term | Meaning |
|---|---|
| **Sample rate** | How many times per second the sound is measured. A rate of 32 kHz can only keep sounds up to 16 kHz. |
| **Bit depth** | How precisely each measurement is stored. Fewer bits add a faint noise, which can bury quiet sounds. |
| **MP3 and Opus** | Formats that make files smaller by changing the sound in ways that people notice less. Their size is set in kilobits per second (kbps). |
| **FLAC** | A format that makes files smaller and decodes to exactly the same sound. |
| **Reference audio** | The full-quality version of each clip (44.1 kHz, 16-bit, mono), used as the basis for comparison. |
| **Spectrogram** | A picture of sound, with time on one axis and frequency on the other. |
| **Embedding** | A list of numbers that a pretrained model uses to describe a clip. |
| **Macro-F1** | A score from 0 to 1 for how well a classifier works. It gives every class the same weight, so rare sounds count as much as common ones. |
| **Margin** | The largest fall in macro-F1 that we accept, which is 0.02 in this study. |
| **Bootstrap** | A way to measure uncertainty by repeatedly resampling the data. We resampled whole recordings, 100,000 times. |
| **Recording group** | All clips cut from one original recording. These clips always stay together, so a model cannot pass a test by recognising a recording it has already heard. |

## How to cite

Please cite the paper when it is available. Until then, you can cite this repository. GitHub shows the details under "Cite this repository", which come from [`CITATION.cff`](CITATION.cff). If you use the datasets, please also cite their authors, as listed in [`data/README.md`](data/README.md).

## Licence

The code is under the [MIT licence](LICENSE). Our summary results, such as scores, verdicts, tables and figures, are under CC BY 4.0. Files made directly from the audio, such as embeddings and predictions, follow the licence of their dataset, so they are for non-commercial use. [`LICENSE-DATA.md`](LICENSE-DATA.md) gives the details.

## Funding and contact

This work was funded by Universitas Lambung Mangkurat (Contract No. 1820/UN8.2/PG/2025).

For questions, please open a GitHub issue or write to Fatma Indriani at f.indriani@ulm.ac.id.
