"""Register the pre-check outputs in results/INDEX.csv."""
import os

from results_index import register

HERE = os.path.dirname(os.path.abspath(__file__))
S = lambda name: os.path.join(HERE, name)  # noqa: E731
P = "precheck"

register("00_precheck/fsc22_inventory.csv",
         "FSC22 as distributed, one row per clip (2,025): class, source file, channels, sample rate, bit depth",
         "inline command, 31 Oct 2026 session (not saved as a script)", P, "protocol 5.1-5.2")
register("00_precheck/fsc22_meta.csv", "FSC22 metadata file as distributed in FSC22.zip",
         "extracted from FSC22.zip", P, "")
register("00_precheck/esc50_meta.csv", "ESC-50 metadata file as distributed (esc50.csv)",
         "extracted from ESC-50-master.zip", P, "protocol 5.8")
register("00_precheck/bandwidth_audit.csv",
         "Band-limiting detector, first pass: detected cutoff per clip (FSC22 reference set plus retained ESC-50 clips)",
         S("bandwidth_audit.py"), P, "")
register("00_precheck/bandwidth_final.csv",
         "Band-limiting under the frozen rule (31 Oct 2026): final cutoff and band class per clip after discarding tonal false alarms",
         S("bandwidth_final.py"), P, "protocol 5.1, 5.8, Appendix B")
register("00_precheck/data_checks.csv",
         "Per-clip data checks: duration, RMS and peak level, clipping, digital padding, downmix loss, "
         "energy share above 4/8/16 kHz, level against the 8-bit noise floor",
         S("data_checks.py"), P, "protocol 5.7, Appendix D")
for name in ["flagged_FSC22_1.png", "flagged_FSC22_2.png", "flagged_FSC22_3.png", "flagged_FSC22_4.png",
             "flagged_ESC-50_1.png"]:
    register("00_precheck/" + name,
             "Spectrum sheet of clips with a detected edge below 16 kHz, used for the band-limiting inspection",
             S("flagged_spectra.py"), P, "protocol 5.1")
for ds in ["FSC22", "ESC-50"]:
    register(f"00_precheck/flagged_steepness_{ds}.csv",
             f"{ds} clips with a detected edge below 16 kHz: drop in dB across 300 Hz at the edge",
             S("flagged_spectra.py"), P, "")
register("00_precheck/shortcut_rule_confusion.csv",
         "Rule 'stored sample rate <= 24 kHz means Handsaw or Chainsaw' on all 2,025 clips: confusion counts",
         S("shortcut_rule.py"), P, "protocol 5.2; RESTI audit (planned)")
register("00_precheck/shortcut_rule_metrics.csv",
         "Same rule: sensitivity, specificity, balanced accuracy, accuracy, accuracy of always answering 'other'",
         S("shortcut_rule.py"), P, "protocol 5.2; RESTI audit (planned)")
register("00_precheck/sample_rate_by_class.csv", "Clips per class and stored sample rate (all 2,025 clips)",
         S("shortcut_rule.py"), P, "")
register("01_meta/benchmark_preprocess_laptop.txt",
         "Preprocessing timing on the laptop, 30 clips, all versions (console output saved verbatim)",
         S("bench_preprocess.py"), P, "Compute_Workflow.md section 2; protocol 8")
