# Source audio

The study uses two public datasets. Git does not hold their audio, because the files are large. After you get them, this folder should look like this:

```text
data/
  FSC22.zip
  ESC-50/ESC-50-master.zip
```

You need the audio only for a full rerun (Level 3 in the [main README](../README.md)). Levels 1 and 2 work without it.

## The quick way

```bash
python reproduce.py get-data
```

This command downloads both datasets. It then compares every audio file that the study uses with the SHA-256 checksums in `results/01_meta/source_checksums.csv`. The report should say `missing: 0` and `different: 0`.

## FSC22

| | |
|---|---|
| **What it is** | 2,025 five-second clips of forest sounds in 27 classes, collected from Freesound |
| **Official home** | [IEEE DataPort, doi:10.21227/40ds-0z76](https://doi.org/10.21227/40ds-0z76). The site asks for a login and a subscription |
| **Copy for this study** | `FSC22.zip` in the [GitHub release](https://github.com/findriani/forest-sound-encoding/releases/tag/v1.0.0), unchanged |
| **Licence** | Creative Commons Attribution 4.0, as stated on the dataset page |
| **File we used** | `FSC22.zip`, 1,346,362,478 bytes, SHA-256 `86ca2a53360647d35fbdbb6042a10458ce4afd729131d7a89f87c51573d12955` |

Please cite both the dataset and its paper:

> M. Bandara, R. Jayasundara, I. Ariyarathne, D. Meedeniya and C. Perera, "FSC22 Dataset," IEEE Dataport, 2022, doi:10.21227/40ds-0z76.

> M. Bandara, R. Jayasundara, I. Ariyarathne, D. Meedeniya and C. Perera, "Forest Sound Classification Dataset: FSC22," *Sensors*, vol. 23, no. 4, Art. no. 2032, 2023, doi:10.3390/s23042032.

The clips first came from [Freesound](https://freesound.org), where each uploader chooses a licence for each sound. If you plan to reuse individual clips, please check their Freesound pages. `results/00_precheck/fsc22_meta.csv` lists the source file name of each clip.

If you download a zip from IEEE DataPort, its name and internal folders may differ from ours. Rename it to `FSC22.zip`. The pipeline finds audio files by name, and `get-data` will tell you whether the content matches.

## ESC-50

| | |
|---|---|
| **What it is** | 2,000 five-second environmental sound clips in 50 classes. We used 13 classes that match FSC22 |
| **Official home** | [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) |
| **Licence** | Creative Commons Attribution-NonCommercial 3.0. Its ESC-10 subset is under Creative Commons Attribution 3.0 |
| **File we used** | `ESC-50-master.zip`, 645,695,005 bytes, SHA-256 `805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce` |

Please cite:

> K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," in *Proceedings of the 23rd ACM International Conference on Multimedia*, 2015, pp. 1015-1018, doi:10.1145/2733373.2806390.

The zip on GitHub may change over time, so its own checksum may differ from ours. The checksum of each audio file is the one that matters, and `get-data` compares those.

## Models that the pipeline downloads

The full rerun also downloads two pretrained models. Neither is stored here.

- **CLAP:** the checkpoint `630k-audioset-best.pt`, from [huggingface.co/lukewys/laion_clap](https://huggingface.co/lukewys/laion_clap). `results/01_meta/clap_check.txt` records its SHA-256.
- **ResNet-18:** the ImageNet weights supplied by `torchvision`.
