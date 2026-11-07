"""Check the main numbers of the paper against a results folder.

Each line gives a statement from the paper, the value printed in the paper and the value computed from the files.
A line passes when the computed value rounds to the printed value. Usage: check_paper_numbers.py RESULTS_FOLDER
"""
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results")
SETTINGS = ["sr32k", "sr16k", "sr8k", "pcm8", "mp3_128", "mp3_64", "mp3_32", "opus_128", "opus_64", "opus_32"]
checks = []


def claim(section, text, computed, printed, decimals=3):
    checks.append((section, text, computed, printed, decimals))


storage = pd.read_csv(R / "02_audio/storage.csv").set_index("version")
flac = storage.at["ref", "encoded_mb_per_hour"]
opus = storage.at["opus_128", "encoded_mb_per_hour"]
claim("Section 2.3", "Uncompressed reference audio, MB per hour", storage.at["ref", "nominal_mb_per_hour"], 317.5, 1)
claim("Section 2.3", "Opus 128 kbps, nominal MB per hour", storage.at["opus_128", "nominal_mb_per_hour"], 57.6, 1)
claim("Section 2.3", "Opus 128 kbps, nominal saving against uncompressed, %",
      100 * (1 - storage.at["opus_128", "nominal_mb_per_hour"] / storage.at["ref", "nominal_mb_per_hour"]), 81.9, 1)
claim("Table 3", "Lossless FLAC, measured MB per hour", flac, 144.5, 1)
claim("Table 3", "Opus 128 kbps, measured MB per hour", opus, 58.4, 1)
claim("Table 3", "8-bit WAV, measured MB per hour", storage.at["pcm8", "encoded_mb_per_hour"], 158.8, 1)
claim("Section 3.1", "Opus 128 kbps, saving against lossless FLAC, %", 100 * (1 - opus / flac), 59.6, 1)
claim("Section 3.1", "Days on a 32 GB card, uncompressed", storage.at["ref", "nominal_days_32gb"], 4, 0)
claim("Section 3.1", "Days on a 32 GB card, FLAC", storage.at["ref", "encoded_days_32gb"], 9, 0)
claim("Section 3.1", "Days on a 32 GB card, Opus 128 kbps", storage.at["opus_128", "encoded_days_32gb"], 23, 0)

folds = pd.read_csv(R / "01_meta/folds.csv")
main = folds[folds.set == "main"]
claim("Table 2", "Clips in the main set", len(main), 1860, 0)
claim("Table 2", "Original recordings in the main set", main.recording.nunique(), 1290, 0)
claim("Section 2.2", "Recording groups after the near-duplicate check", main.rec_group.nunique(), 1274, 0)
for group, clips in [("animal", 521), ("environment", 450), ("human", 889)]:
    claim("Table 2", f"Clips, {group} sounds", int((main.group == group).sum()), clips, 0)

overall = pd.read_csv(R / "06_metrics/metrics_overall_fsc22.csv")
ref = overall[(overall.train_version == "ref") & (overall.test_version == "ref")]
clap = ref[ref.model == "clap"].iloc[0]
claim("Section 3.1", "CLAP macro-F1 with reference audio", clap.macro_f1, 0.838)
claim("Section 3.1", "CLAP macro-F1, animal sounds", clap.f1_animal, 0.761)
claim("Section 3.1", "CLAP macro-F1, environmental sounds", clap.f1_environment, 0.808)
claim("Section 3.1", "CLAP macro-F1, human-activity sounds", clap.f1_human, 0.905)
for seed, score in [(1, 0.634), (2, 0.661), (3, 0.666)]:
    claim("Section 3.1", f"CNN macro-F1 with reference audio, seed {seed}",
          ref[(ref.model == "cnn") & (ref.seed == seed)].iloc[0].macro_f1, score)

combined = pd.read_csv(R / "06_metrics/verdicts_combined.csv")
accepted = combined[combined.combined_verdict == "Acceptable for all three groups"]
accepted = accepted[accepted.setting.isin(SETTINGS)]
names = lambda model, scenario: sorted(accepted[(accepted.model == model) & (accepted.scenario == scenario)].setting)  # noqa: E731
claim("Section 3.1", "CLAP, Scenario A: settings accepted for all groups are 32 kHz and Opus 128 kbps",
      float(names("clap", "A") == ["opus_128", "sr32k"]), 1, 0)
claim("Section 3.1", "CLAP, Scenario B: the only setting accepted for all groups is 32 kHz",
      float(names("clap", "B") == ["sr32k"]), 1, 0)
claim("Section 3.1", "CNN: number of settings accepted for all groups", len(accepted[accepted.model == "cnn"]), 0, 0)

v = pd.read_csv(R / "06_metrics/verdicts.csv")
main_v = v[v.group != "all"]
one = lambda m, sc, st, g: main_v[(main_v.model == m) & (main_v.scenario == sc) & (main_v.setting == st) & (main_v.group == g)].iloc[0]  # noqa: E731
claim("Section 3.1", "CLAP A, 8 kHz, environmental: change in macro-F1", one("clap", "A", "sr8k", "environment").delta, -0.100)
claim("Section 3.1", "CLAP A, 8-bit, environmental: change in macro-F1", one("clap", "A", "pcm8", "environment").delta, -0.084)
claim("Section 3.1", "CLAP A, Opus 64 kbps, animal: lower bound", one("clap", "A", "opus_64", "animal").lo_bonferroni, -0.0203, 4)
claim("Section 3.1", "CLAP B, Opus 64 kbps, animal: lower bound", one("clap", "B", "opus_64", "animal").lo_bonferroni, -0.0206, 4)
claim("Section 3.1", "CLAP B, Opus 128 kbps, environmental: lower bound", one("clap", "B", "opus_128", "environment").lo_bonferroni, -0.0212, 4)
cnn_a = main_v[(main_v.model == "cnn") & (main_v.scenario == "A") & main_v.setting.isin(SETTINGS)]
cnn_b = main_v[(main_v.model == "cnn") & (main_v.scenario == "B") & main_v.setting.isin(SETTINGS)]
claim("Section 3.1", "CNN A: smallest loss in macro-F1", cnn_a.delta.max(), -0.11, 2)
claim("Section 3.1", "CNN A: largest loss in macro-F1", cnn_a.delta.min(), -0.34, 2)
claim("Section 3.1", "CNN A: results that are not 'too much loss'", int((cnn_a.verdict != "Too much loss").sum()), 0, 0)
claim("Section 3.1", "CNN B: lowest change in macro-F1", cnn_b.delta.min(), -0.020)
claim("Section 3.1", "CNN B: highest change in macro-F1", cnn_b.delta.max(), 0.064)
claim("Section 3.1", "CNN B: lowest lower bound", cnn_b.lo_bonferroni.min(), -0.090)
claim("Section 3.1", "CNN B: highest lower bound", cnn_b.lo_bonferroni.max(), -0.024)
full = pd.read_csv(R / "06_metrics/verdicts_fullband_only.csv")
keys = ["model", "scenario", "setting", "group"]
joined = main_v.merge(full[full.group != "all"], on=keys, suffixes=("", "_full"))
claim("Section 3.1", "Group verdicts compared without band-limited clips", len(joined), 126, 0)
claim("Section 3.1", "Group verdicts that change without band-limited clips", int((joined.verdict != joined.verdict_full).sum()), 1, 0)

esc = pd.read_csv(R / "08_esc50/esc50_13class_metrics.csv")
esc_ref = esc[(esc.train_version == "ref") & (esc.test_version == "ref")]
pick = lambda d, s, m: esc_ref[(esc_ref.dataset == d) & (esc_ref.subset == s) & (esc_ref.model == m) & (esc_ref.seed.isna() | (esc_ref.seed == 1))].iloc[0].macro_f1  # noqa: E731
claim("Section 3.1", "ESC-50 primary set, CLAP macro-F1", pick("ESC-50", "primary", "clap"), 0.927)
claim("Section 3.1", "ESC-50 primary set, CNN macro-F1", pick("ESC-50", "primary", "cnn"), 0.580)
claim("Section 3.1", "Same 13 classes in FSC22, CLAP macro-F1", pick("FSC22", "13 classes", "clap"), 0.901)
claim("Section 3.1", "Same 13 classes in FSC22, CNN macro-F1", pick("FSC22", "13 classes", "cnn"), 0.693)

band = pd.read_csv(R / "03_audit/cnn_band_diagnostic_conditions.csv").macro_f1.tolist()
for name, value, printed in zip(["Reference", "32 kHz", "Reference with 32 kHz upper bands", "32 kHz with reference upper bands"],
                                band, [0.634, 0.446, 0.445, 0.634]):
    claim("Table 4", f"Band-exchange test: {name}", value, printed)

short = pd.read_csv(R / "03_audit/shortcut_cnn_summary.csv")
claim("Section 3.3", "Native CNN finds this many of 150 saw clips", short.iloc[0].sensitivity * 150, 145, 0)
claim("Section 3.3", "Low-pass CNN finds this many of 150 saw clips", short.iloc[1].sensitivity * 150, 132, 0)
claim("Section 3.3", "Other clips labelled as saws after low-pass filtering", short.iloc[2].other_labelled_handsaw_or_chainsaw * 1874, 817, 0)
leak = pd.read_csv(R / "03_audit/leakage_clap_summary.csv").set_index("split_type")
claim("Section 3.3", "CLAP macro-F1 with random splits", leak.at["random", "macro_f1_mean"], 0.913)
claim("Section 3.3", "CLAP macro-F1 with recording-grouped splits", leak.at["grouped", "macro_f1_mean"], 0.844)
claim("Section 3.3", "Gap between the two kinds of split", leak.at["grouped", "gap_random_minus_grouped"], 0.069)

coef = pd.read_csv(R / "07_fragility/clip_level_coefficients.csv")
level = coef[(coef.term == "level (z)") & (coef.setting == "pcm8")].set_index("model")
for model, (estimate, lo, hi) in {"clap": (-0.69, -0.88, -0.48), "cnn": (-0.58, -0.75, -0.43)}.items():
    claim("Section 3.4", f"Level coefficient at 8-bit, {model}", level.at[model, "estimate"], estimate, 2)
    claim("Section 3.4", f"Lower end of its 95% interval, {model}", level.at[model, "lo_2_5"], lo, 2)
    claim("Section 3.4", f"Upper end of its 95% interval, {model}", level.at[model, "hi_97_5"], hi, 2)
q = pd.read_csv(R / "figures/fig4_level_quartiles.csv")
share = lambda m, st, k: 100 * q[(q.model == m) & (q.setting == st) & (q.quarter == k)].iloc[0].share_misclassified  # noqa: E731
claim("Section 3.4", "CLAP 8-bit, quietest quarter misclassified, %", share("clap", "pcm8", 1), 20.3, 1)
claim("Section 3.4", "CLAP 8-bit, loudest quarter misclassified, %", share("clap", "pcm8", 4), 6.6, 1)
claim("Section 3.4", "CNN 8-bit, quietest quarter misclassified, %", share("cnn", "pcm8", 1), 59.5, 1)
claim("Section 3.4", "CNN 8-bit, third quarter misclassified, %", share("cnn", "pcm8", 3), 31.8, 1)
claim("Section 3.4", "CNN 16 kHz, quietest quarter misclassified, %", share("cnn", "sr16k", 1), 55.9, 1)

failed = 0
for section, text, computed, printed, decimals in checks:
    ok = abs(float(computed) - printed) <= 0.5 * 10 ** (-decimals) + 1e-12
    failed += not ok
    print(f"{'ok ' if ok else 'NO '} {section:12} {text}: paper {printed}, files {float(computed):.{max(decimals, 1) + 1}f}")
print(f"\n{len(checks) - failed} of {len(checks)} numbers match the paper.")
sys.exit(1 if failed else 0)
