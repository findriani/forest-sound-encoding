"""Build the tables of the manuscript and its supplement (Markdown) from the files in ../results, so every
number in the tables can be regenerated. Writes papermanuscript/tables_generated.md.

Run from the project folder:  PYTHONPATH=code .venv/Scripts/python.exe papermanuscript/make_tables.py"""
from pathlib import Path

import pandas as pd

from suarahutan import config as C

HERE = Path(__file__).resolve().parent
R = C.RESULTS
GROUP_NAMES = {"animal": "Animal", "environment": "Environmental", "human": "Human activity"}
LABELS = {"ref": "44.1 kHz, 16-bit (reference)", "sr32k": "32 kHz, 16-bit", "sr16k": "16 kHz, 16-bit",
          "sr8k": "8 kHz, 16-bit", "pcm8": "44.1 kHz, 8-bit", "mp3_128": "MP3 128 kbps", "mp3_64": "MP3 64 kbps",
          "mp3_32": "MP3 32 kbps", "opus_128": "Opus 128 kbps", "opus_64": "Opus 64 kbps", "opus_32": "Opus 32 kbps"}
SYMBOL = {"Acceptable": "✓", "Not established": "○", "Too much loss": "✗"}


def md(df, right=()):  # right: columns to right-align (numbers)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---:" if c in right else "---" for c in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def table1():
    f = pd.read_csv(C.META / "folds.csv")
    m = f[f.set == "main"]
    rows = []
    for g, classes in C.GROUPS.items():
        d = m[m.group == g]
        rows.append({"Sound group": GROUP_NAMES[g], "Classes": ", ".join(classes), "Clips": f"{len(d):,}",
                     "Original recordings": f"{d.recording.nunique():,}"})
    rows.append({"Sound group": "Total", "Classes": f"{len(C.CLASSES24)} classes", "Clips": f"{len(m):,}",
                 "Original recordings": f"{m.recording.nunique():,}"})
    return md(pd.DataFrame(rows))


def table2():  # measured file sizes only, one baseline (the FLAC reference); nominal values are in the text
    s = pd.read_csv(R / "02_audio" / "storage.csv").set_index("version")
    fmt = {"FLAC": "FLAC", "WAV 8-bit": "WAV", "MP3": "MP3", "OPUS": "Opus"}
    rows = []
    for v in ["ref"] + C.SETTINGS:
        r = s.loc[v]
        row = {"Setting": LABELS[v], "File format": fmt[r.encoded_format],
               "Storage, MB per hour": f"{r.encoded_mb_per_hour:.1f}",
               "Size relative to reference": f"{100 * r.encoded_mb_per_hour / s.loc['ref', 'encoded_mb_per_hour']:.1f}%"}
        rows.append({k: f"**{x}**" for k, x in row.items()} if v == "ref" else row)
    return md(pd.DataFrame(rows), right=("Storage, MB per hour", "Size relative to reference"))


def table3():
    v = pd.read_csv(R / "06_metrics" / "verdicts.csv")
    v = v[v.group != "all"]
    s = pd.read_csv(R / "02_audio" / "storage.csv").set_index("version")
    rows = []
    for st in C.SETTINGS:
        row = {"Setting": LABELS[st], "MB per hour": f"{s.loc[st, 'encoded_mb_per_hour']:.1f}"}  # measured, as in Table 3
        for model, name in [("clap", "CLAP"), ("cnn", "CNN")]:
            for scen in ["A", "B"]:
                d = v[(v.model == model) & (v.scenario == scen) & (v.setting == st)].set_index("group")
                row[f"{name}, Scenario {scen}"] = " ".join(SYMBOL[d.loc[g, "verdict"]] for g in C.GROUPS)
        rows.append(row)
    return md(pd.DataFrame(rows), right=("MB per hour",))


def table_esc50(subset="primary"):  # protocol 5.7: the full-band clips are the primary set, all clips a sensitivity check
    e = pd.read_csv(R / "08_esc50" / "esc50_13class_metrics.csv")
    e = e[(e.dataset == "ESC-50") & (e.subset == subset)]
    rows = []
    for st in ["ref"] + C.SETTINGS:
        row = {"Setting": LABELS[st]}
        for model, name in [("clap", "CLAP"), ("cnn", "CNN")]:
            for scen, tr in [("A", "ref"), ("B", st)]:
                d = e[(e.model == model) & (e.train_version == tr) & (e.test_version == st)]
                row[f"{name}, Scenario {scen}"] = f"{d.macro_f1.iloc[0]:.3f}" if len(d) else ""
        rows.append(row)
    return md(pd.DataFrame(rows))


def table_audit():  # two panels: (A) sample-rate shortcut, (B) recording reuse
    r = pd.read_csv(R / "00_precheck" / "shortcut_rule_metrics.csv").set_index("metric").value
    a = pd.read_csv(R / "03_audit" / "shortcut_cnn_summary.csv").set_index("comparison")
    k = pd.read_csv(R / "03_audit" / "leakage_clap_summary.csv").set_index("split_type")
    nums = ("Sensitivity", "Specificity", "Balanced accuracy")
    rows = [{"Method and audio condition": name, **dict(zip(nums, (f"{x.sensitivity:.3f}", f"{x.specificity:.3f}",
                                                                  f"{x.balanced_accuracy:.3f}")))}
            for name, x in [("Stored sample-rate rule", r),
                            ("CNN trained and tested on native audio", a.loc["native model, native audio"]),
                            ("CNN trained and tested on 12 kHz low-pass audio",
                             a.loc["12 kHz low-pass model, low-pass audio"])]]
    mix = a.loc["native model, low-pass audio (other 24 classes only)"]
    note = (f"Native-trained CNN on 12 kHz low-pass versions of the other 24 classes: "
            f"{round(mix.other_labelled_handsaw_or_chainsaw * mix.clips)} of {int(mix.clips):,} clips "
            f"({100 * mix.other_labelled_handsaw_or_chainsaw:.1f}%) labelled Handsaw or Chainsaw.")
    ra, gr = k.loc["random"], k.loc["grouped"]
    reuse = [{"CLAP evaluation split": "Random", "Mean macro-F1": f"{ra.macro_f1_mean:.3f}"},
             {"CLAP evaluation split": "Grouped by recording group", "Mean macro-F1": f"{gr.macro_f1_mean:.3f}"},
             {"CLAP evaluation split": "**Observed difference**", "Mean macro-F1": f"**{ra.gap_random_minus_grouped:.3f}**"}]
    ranges = (f"Ranges across the {int(ra.splits)} split assignments: {ra.macro_f1_min:.3f} to {ra.macro_f1_max:.3f} "
              f"(random) and {gr.macro_f1_min:.3f} to {gr.macro_f1_max:.3f} (grouped).")
    return ("A. Sample-rate shortcut\n\n" + md(pd.DataFrame(rows), right=nums) + "\n\n" + note
            + "\n\nB. Recording reuse\n\n" + md(pd.DataFrame(reuse), right=("Mean macro-F1",)) + "\n\n" + ranges)


def table_diagnostic(full=True):  # full: the supplement version with Lion share and agreement
    c = pd.read_csv(R / "03_audit" / "cnn_band_diagnostic_conditions.csv")
    if not full:  # two columns for the manuscript; "upper bands" = the 13 highest mel bands, defined in the text
        short = {"reference": "Reference", "32 kHz": "32 kHz",
                 "reference, bands above 15 kHz from 32 kHz": "Reference with 32 kHz upper bands",
                 "32 kHz, bands above 15 kHz from reference": "32 kHz with reference upper bands"}
        rows = [{"CNN input": short[r.condition], "Macro-F1": f"{r.macro_f1:.3f}"} for r in c.itertuples()]
        return md(pd.DataFrame(rows), right=("Macro-F1",))
    names = {"reference": "Reference", "32 kHz": "32 kHz",
             "reference, bands above 15 kHz from 32 kHz": "Reference, 13 highest bands from 32 kHz",
             "32 kHz, bands above 15 kHz from reference": "32 kHz, 13 highest bands from reference"}
    rows = [{"Spectrogram given to the reference CNN": names[r.condition], "Macro-F1": f"{r.macro_f1:.3f}",
             "Clips predicted as Lion": f"{100 * r.share_predicted_lion:.1f}%",
             "Same prediction as with reference input": f"{100 * r.agreement_with_reference_condition:.1f}%"}
            for r in c.itertuples()]
    return md(pd.DataFrame(rows))


if __name__ == "__main__":
    text = "\n\n".join([
        "# Tables generated from ../results (do not edit by hand; rerun make_tables.py)",
        "Table 1 (closest studies) is written by hand in manuscript.md. Tables S1 to S3 are printed in "
        "supplementary_material.md.",
        "## Table 2. Dataset by sound group\n\n" + table1(),
        "## Table 3. Storage decision table, storage columns (mean file size of the 1,860 five-second clips scaled "
        "to one hour; baseline: FLAC reference; the verdict columns are in "
        "../results/06_metrics/storage_decision_table.csv)\n\n" + table2(),
        "## Verdicts per sound group behind Figure 3 (not printed in the manuscript; animal, environmental, "
        "human activity): ✓ acceptable, ○ not established, ✗ too much loss\n\n" + table3(),
        "## Table 4. Band-exchange test at 32 kHz (seed-1 reference CNN, five folds, 1,860 clips)\n\n"
        + table_diagnostic(full=False),
        "## Table S1. ESC-50 external check, macro-F1 over the 13 shared classes. Panel A: primary set "
        "(337 full-band clips)\n\n" + table_esc50("primary"),
        "## Table S1, panel B: all 433 clips (sensitivity check)\n\n" + table_esc50("all"),
        "## Table S2. Band-exchange test at 32 kHz with Lion predictions and agreement (seed-1 reference CNN, "
        "five folds, 1,860 clips)\n\n" + table_diagnostic(),
        "## Table S3. Dataset audit results (two panels)\n\n" + table_audit(),
    ])
    (HERE / "tables_generated.md").write_text(text + "\n", encoding="utf-8")
    print(text)
