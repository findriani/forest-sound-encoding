"""Sample-rate shortcut on all 2,025 FSC22 clips: does "stored sample rate
<= 24 kHz" identify Handsaw and Chainsaw? Writes the confusion matrix, the
summary metrics and the sample rates per class to results/00_precheck/."""
import os

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "00_precheck")

inv = pd.read_csv(os.path.join(OUT, "fsc22_inventory.csv"))
actual = inv["Class Name"].isin(["Handsaw", "Chainsaw"]).map({True: "Handsaw or Chainsaw", False: "other"})
pred = (inv.sr <= 24000).map({True: "Handsaw or Chainsaw", False: "other"})
cm = pd.crosstab(actual, pred).stack().rename("clips").reset_index()
cm.columns = ["actual", "predicted", "clips"]
cm.to_csv(os.path.join(OUT, "shortcut_rule_confusion.csv"), index=False)

pos, hit = actual == "Handsaw or Chainsaw", actual == pred
sens, spec = hit[pos].mean(), hit[~pos].mean()
pd.DataFrame({"metric": ["clips", "sensitivity", "specificity", "balanced_accuracy", "accuracy",
                         "accuracy_always_other"],
              "value": [len(inv), sens, spec, (sens + spec) / 2, hit.mean(), (~pos).mean()]}
             ).to_csv(os.path.join(OUT, "shortcut_rule_metrics.csv"), index=False)

by = inv.groupby(["Class Name", "sr"]).size().rename("clips").reset_index()
by.columns = ["class", "sr", "clips"]
by.to_csv(os.path.join(OUT, "sample_rate_by_class.csv"), index=False)
print(cm.to_string(index=False))
print(f"sensitivity {sens:.3f} specificity {spec:.3f} balanced accuracy {(sens + spec) / 2:.3f}")
