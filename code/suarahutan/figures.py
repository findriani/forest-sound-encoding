"""Stage 4 figures. Each figure is saved as PNG (300 dpi) with a CSV of exactly the plotted values."""
import numpy as np
import pandas as pd

from . import config as C
from .common import register, write_csv

SCRIPT = __file__
GROUP_LABEL = {"animal": "Animal", "environment": "Environmental", "human": "Human activity"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def change_vs_size():
    """Figure 2: change in group macro-F1 (with Bonferroni bounds) against nominal storage per hour."""
    v = pd.read_csv(C.RESULTS / "06_metrics" / "verdicts.csv")
    st = pd.read_csv(C.RESULTS / "02_audio" / "storage.csv").set_index("version")
    d = v[(v.group != "all") & (v.setting.isin(C.SETTINGS))].copy()
    d["mb_per_hour"] = st.loc[d.setting, "nominal_mb_per_hour"].to_numpy()
    d["label"] = [C.VERSIONS[s]["label"] for s in d.setting]
    cols = ["model", "scenario", "group", "setting", "label", "mb_per_hour", "delta", "lo_bonferroni",
            "hi_bonferroni", "verdict"]
    data = d[cols].sort_values(cols[:3] + ["mb_per_hour"])
    plt = _plt()
    models = sorted(data.model.unique())
    fig, axes = plt.subplots(len(models), 3, figsize=(13, 3.6 * len(models)), sharex=True, sharey=True, squeeze=False)
    kinds = {"sample rate": ("o", lambda s: s.startswith("sr")), "8-bit": ("s", lambda s: s == "pcm8"),
             "MP3": ("^", lambda s: s.startswith("mp3")), "Opus": ("v", lambda s: s.startswith("opus"))}
    shift = {"sample rate": 1.0, "8-bit": 1.0, "MP3": 0.93, "Opus": 1.07}
    for i, model in enumerate(models):
        for j, g in enumerate(GROUP_LABEL):
            ax = axes[i, j]
            ax.axhline(0, color="0.6", lw=0.8)
            ax.axhline(-C.BOOT["margin"], color="tab:red", lw=0.8, ls="--")
            for scen, color in [("A", "tab:blue"), ("B", "tab:orange")]:
                s = data[(data.model == model) & (data.group == g) & (data.scenario == scen)]
                for kind, (mk, match) in kinds.items():
                    ss = s[[match(x) for x in s.setting]]
                    if ss.empty:
                        continue
                    x = ss.mb_per_hour * shift[kind] * (1.02 if scen == "B" else 0.98)
                    ax.errorbar(x, ss.delta, yerr=[ss.delta - ss.lo_bonferroni, ss.hi_bonferroni - ss.delta],
                                fmt=mk, color=color, ms=5, lw=0.8, capsize=2,
                                label=f"Scenario {scen}, {kind}" if i == 0 and j == 0 else None)
            ax.set_xscale("log")
            ax.set_xlim(10, 400)
            ax.set_title(f"{model.upper()}: {GROUP_LABEL[g]}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Change in group macro-F1")
            if i == len(models) - 1:
                ax.set_xlabel("Nominal storage (MB per hour, log scale)")
    fig.legend(loc="lower center", ncol=8, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, data, "fig2_change_vs_storage", "Figure 2: change in group macro-F1 with Bonferroni bounds against "
         "nominal storage per hour, by model, group and scenario (dashed line: -0.02 margin)",
         "RESTI Figure 2 (planned)")


def fragility_panel():
    """Figure 3: class recall change at 16 kHz and 8-bit (Scenario A) against both class properties."""
    cl = pd.read_csv(C.RESULTS / "07_fragility" / "class_level.csv")
    cors = pd.read_csv(C.RESULTS / "07_fragility" / "class_correlations.csv")
    data = cl[cl.setting.isin(["sr16k", "pcm8"])]
    plt = _plt()
    for model in sorted(data.model.unique()):
        d = data[data.model == model]
        fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), sharey="row")
        for i, setting in enumerate(["sr16k", "pcm8"]):
            for j, (prop, col, xl) in enumerate([("high-frequency share", "hf_share_median",
                                                   "Median energy share above 8 kHz (log)"),
                                                  ("recorded level", "level_median_dbfs", "Median level (dBFS)")]):
                ax = axes[i, j]
                s = d[d.setting == setting]
                for g, color in zip(GROUP_LABEL, ["tab:green", "tab:blue", "tab:red"]):
                    ss = s[s.group == g]
                    ax.scatter(ss[col], ss.recall_change, color=color, s=22, label=GROUP_LABEL[g])
                    for r in ss.itertuples():
                        ax.annotate(r.cls, (getattr(r, col), r.recall_change), fontsize=6, alpha=0.7)
                if col == "hf_share_median":
                    ax.set_xscale("log")
                rho = cors[(cors.model == model) & (cors.setting == setting) & (cors.property == prop)]
                rtxt = f"Spearman ρ = {rho.spearman_rho.iloc[0]:.2f}" if len(rho) else ""
                ax.set_title(f"{C.VERSIONS[setting]['label']}: {prop}\n{rtxt}", fontsize=9)
                ax.axhline(0, color="0.6", lw=0.8)
                ax.set_xlabel(xl, fontsize=8)
                if j == 0:
                    ax.set_ylabel("Change in class recall (Scenario A)")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        save(fig, d, f"fig3_fragility_{model}", f"Figure 3 ({model.upper()}): class recall change at 16 kHz and "
             "8-bit against class medians of high-frequency share and recorded level", "RESTI Figure 3 (planned)")


def save(fig, data, name, description, used_in=""):
    out = C.RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    _plt().close(fig)
    write_csv(out / f"{name}.csv", data)
    register(f"figures/{name}.png", description, SCRIPT, "stage4", used_in)
    register(f"figures/{name}.csv", f"Plotted values for {name}.png", SCRIPT, "stage4", used_in)


def run():
    if (C.RESULTS / "06_metrics" / "verdicts.csv").is_file():
        change_vs_size()
    if (C.RESULTS / "07_fragility" / "class_level.csv").is_file():
        fragility_panel()
