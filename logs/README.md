# Logs of the original runs

| Folder | What it holds |
|---|---|
| `pod/` | Cloud machine: setup, audio processing, throughput tests and the training queue. `diagnostic_download_sha256.txt` lists the checksums of the band-exchange inputs |
| `laptop/` | Laptop: CLAP classifiers, statistics, figures and the band-exchange test |
| `cnn_jobs/` | One folder per CNN training job: the training log and a summary with the best epoch and the run time |

Cloud machine IDs were replaced by `pod-1` and `pod-2`, and one local folder path was shortened to `<python>`. Nothing else was changed.
