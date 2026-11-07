#!/usr/bin/env bash
# Stage 1, after the alignment follow-up (1 Nov 2026): accept the quality checks with the documented
# reason, delete the packed log-mel chunks, list the near-duplicate pairs. Run through run.sh.
set -euo pipefail
P="$SH_ROOT/env/venv/bin/python"
"$P" -m suarahutan pack --accept-qc "43 Opus clip-versions failed the alignment rule; follow-up in 02_audio/qc_shifted_followup.csv: 13 are low-frequency phase only (76-79% of energy below 20 Hz, lag 0 to -2 after a 50 Hz high-pass), 28 are sub-frame waveform lags of 3-42 samples with aligned spectrograms, 2 have envelope estimates of +-1 frame but waveform lags of 3 and 10 samples. No genuine delay."
"$P" -m suarahutan clean
"$P" -m suarahutan neardup
echo STAGE1-ALL-DONE
