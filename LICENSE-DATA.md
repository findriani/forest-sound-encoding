# Licences for data and results

| What | Licence |
|---|---|
| Code (`code/`, `precheck/`, `papermanuscript/*.py`, `reproduce.py`) | [MIT](LICENSE) |
| Files made directly from FSC22 audio or copied from its metadata: the `clap_fsc22_*` embeddings, the per-clip FSC22 predictions (`fsc22` and `audit26` files in `results/05_predictions/`, and `results/03_audit/cnn_band_diagnostic_predictions.csv`), `results/00_precheck/fsc22_meta.csv` and `fsc22_inventory.csv`, and the CNN models and spectrograms in the GitHub release | [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as for the FSC22 copy that we used |
| Results and embeddings derived from ESC-50. These files have `esc50` or `ESC-50` in their name or rows | [Creative Commons Attribution-NonCommercial 3.0](https://creativecommons.org/licenses/by-nc/3.0/), as for ESC-50 itself |
| Earlier versions of results, in `superseded_results.tar.xz` in the GitHub release | The same licence as the current file of that kind |
| All other results and documents, such as scores, verdicts, data splits, tables, figures and notes | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FSC22 audio (not stored here) | Set by its authors. Kaggle lists CC BY-NC-SA 4.0 and IEEE DataPort lists CC BY 4.0. See [`data/README.md`](data/README.md) |
| ESC-50 audio (not stored here) | Set by its authors, see [its repository](https://github.com/karolpiczak/ESC-50) |

We used the Kaggle copy of FSC22, so we apply its terms, which are the stricter of the two.

The clips in both datasets first came from Freesound, where each uploader chooses a licence for each sound. We did not check those licences clip by clip, so please check the Freesound page of any clip that you reuse. Please credit the datasets as shown in [`data/README.md`](data/README.md).
