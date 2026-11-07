"""Manifest (one row per clip, from the pre-check outputs) and source checksums."""
import os
import re
import zipfile

import pandas as pd

from . import config as C
from .common import now, register, sha256_file, write_csv, write_text

SCRIPT = __file__


def recording_id(source):
    """Freesound ID when the source name starts with one; otherwise the lower-case stem without a
    trailing ' (n)' or '-n' (same rule as precheck/protocol_counts.py)."""
    stem = os.path.splitext(str(source))[0].strip()
    m = re.match(r"^(\d+)", stem)
    if m:
        return "fs:" + m.group(1)
    return "src:" + re.sub(r"(\s*\(\d+\)|-\d+)$", "", stem).lower()


def build():
    inv = pd.read_csv(C.PRECHECK / "fsc22_inventory.csv")
    band = pd.read_csv(C.PRECHECK / "bandwidth_final.csv")
    checks = pd.read_csv(C.PRECHECK / "data_checks.csv")
    esc = pd.read_csv(C.PRECHECK / "esc50_meta.csv")

    f = pd.DataFrame({
        "dataset": "fsc22", "file": inv["Dataset File Name"], "source": inv["Source File Name"].astype(str),
        "cls_orig": inv["Class Name"], "native_sr": inv.sr, "channels": inv.ch, "bits": inv.bits})
    f["uid"] = "fsc22:" + f.file.str.replace(".wav", "", regex=False)
    f["cls"] = f.cls_orig.map(lambda c: C.MERGE.get(c, c))
    f["recording"] = f.source.map(recording_id)
    f["set"] = "main"
    f.loc[f.cls_orig.isin(["Handsaw", "Chainsaw"]) | (f.native_sr < C.SR), "set"] = "audit_only"
    f.loc[f.file == C.DUPLICATE, "set"] = "excluded"
    f["note"] = ""
    f.loc[f.cls_orig.isin(["Handsaw", "Chainsaw"]), "note"] = "Handsaw/Chainsaw: sample-rate shortcut"
    f.loc[~f.cls_orig.isin(["Handsaw", "Chainsaw"]) & (f.native_sr < C.SR), "note"] = "stored below 44.1 kHz"
    f.loc[f.file == C.DUPLICATE, "note"] = "exact duplicate of a Helicopter clip"

    e = esc[esc.category.isin(C.ESC_MAP)].copy()
    e = pd.DataFrame({"dataset": "esc50", "file": e.filename, "source": e.src_file.astype(str),
                      "cls_orig": e.category, "native_sr": C.SR, "channels": 1, "bits": 16, "esc_fold": e.fold})
    e["uid"] = "esc50:" + e.file.str.replace(".wav", "", regex=False)
    e["cls"] = e.cls_orig.map(C.ESC_MAP)
    e["recording"] = "fs:" + e.source
    shared = e.recording.isin(set(f.recording))
    e["set"] = "esc"
    e.loc[shared, "set"] = "excluded"
    e["note"] = ""
    e.loc[shared, "note"] = "recording also in FSC22"

    m = pd.concat([f, e], ignore_index=True)
    m["group"] = m.cls.map(C.GROUP_OF)
    b = band.assign(dataset=band.dataset.map({"FSC22": "fsc22", "ESC-50": "esc50"}))
    m = m.merge(b[["dataset", "file", "cutoff_final", "band_final"]], on=["dataset", "file"], how="left")
    ch = checks.assign(dataset=checks.dataset.map({"FSC22": "fsc22", "ESC-50": "esc50"}))
    m = m.merge(ch[["dataset", "file", "downmix_db"]], on=["dataset", "file"], how="left")
    m = m.rename(columns={"cutoff_final": "band_cutoff_hz", "band_final": "band", "downmix_db": "precheck_downmix_db"})
    m["esc_primary"] = (m.set == "esc") & (m.band == "full")
    m["chunk"] = ""
    for s in C.VERSION_SETS:
        idx = m.index[m.set == s]
        m.loc[idx, "chunk"] = [f"{s}_{i // C.CHUNK_CLIPS:03d}" for i in range(len(idx))]
    cols = ["uid", "dataset", "file", "set", "cls", "cls_orig", "group", "recording", "source", "native_sr",
            "channels", "bits", "band", "band_cutoff_hz", "precheck_downmix_db", "esc_fold", "esc_primary", "chunk",
            "note"]
    m = m[cols]

    main, esc_ = m[m.set == "main"], m[m.set == "esc"]
    checks_ = {"main clips": (len(main), 1860), "main recordings": (main.recording.nunique(), 1290),
               "audit clips": (int(m.set.isin(["main", "audit_only"]).sum()), 2024),
               "ESC-50 retained": (len(esc_), 443), "ESC-50 primary": (int(m.esc_primary.sum()), 347),
               "main full band": (int((main.band == "full").sum()), 1768),
               "main classes": (main.cls.nunique(), 24)}
    bad = {k: v for k, v in checks_.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"manifest counts differ from the protocol: {bad}")
    write_csv(C.META / "manifest.csv", m)
    register("01_meta/manifest.csv", "One row per clip (FSC22 and the 13 ESC-50 classes): set, class, group, "
             "recording, native format, band flag, chunk; excluded clips kept with the reason", SCRIPT, "stage0",
             "protocol 5.1, 5.8")
    print(m.groupby(["dataset", "set"]).size().to_string())
    return m


def load():
    return pd.read_csv(C.META / "manifest.csv", keep_default_na=False,
                       dtype={"source": str, "esc_fold": str, "chunk": str})


def checksums():
    """Per-file SHA-256 of every WAV in both source zips (made once from the laptop copy)."""
    import hashlib
    rows, zips = [], []
    for ds, name in C.ZIPS.items():
        path = C.DATA / name if ds == "fsc22" else C.DATA / "ESC-50" / name
        if not path.is_file():
            path = C.DATA / name
        zips.append(f"{name}\t{path.stat().st_size}\t{sha256_file(path)}")
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(".wav"):
                    rows.append({"dataset": ds, "file": info.filename.rsplit("/", 1)[-1], "member": info.filename,
                                 "bytes": info.file_size,
                                 "sha256": hashlib.sha256(z.read(info)).hexdigest()})
    df = pd.DataFrame(rows).sort_values(["dataset", "file"])
    write_csv(C.META / "source_checksums.csv", df)
    write_text(C.META / "source_zips.txt", f"# {now()}\nzip\tbytes\tsha256\n" + "\n".join(zips) + "\n")
    register("01_meta/source_checksums.csv", "SHA-256 of every WAV file in FSC22.zip and ESC-50-master.zip "
             "(laptop copy), used to verify copies on RunPod", SCRIPT, "stage0")
    register("01_meta/source_zips.txt", "Size and SHA-256 of the two source zips (laptop copy)", SCRIPT, "stage0")
    print(df.groupby("dataset").size().to_string())


def verify(zip_paths):
    """Compare WAV files in the given zips with source_checksums.csv by file name."""
    import hashlib
    ref = pd.read_csv(C.META / "source_checksums.csv")
    need = load()
    need = need[need.set != "excluded"]
    got = {}
    for p in zip_paths:
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(".wav"):
                    got[info.filename.rsplit("/", 1)[-1]] = hashlib.sha256(z.read(info)).hexdigest()
    want = ref.set_index("file").sha256
    missing = [f for f in need.file if f not in got]
    differ = [f for f in need.file if f in got and got[f] != want.get(f)]
    text = (f"# {now()}\nzips: {', '.join(map(str, zip_paths))}\nfiles needed: {len(need)}\n"
            f"missing: {len(missing)}\ndifferent: {len(differ)}\n"
            + "".join(f"missing\t{f}\n" for f in missing) + "".join(f"different\t{f}\n" for f in differ))
    write_text(C.META / "source_verify.txt", text)
    print(text)
    if missing or differ:
        raise SystemExit("source files do not match the laptop copy")
