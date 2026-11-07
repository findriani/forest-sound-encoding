"""Shared helpers: atomic writes, hashing, seeds, the results index and the run log."""
import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import socket
import sys
import zlib
from pathlib import Path

import numpy as np

from . import config as C


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def tmp_of(path):
    path = Path(path)
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def replace(tmp, path):
    os.replace(tmp, path)


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_of(path)
    with open(t, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    replace(t, path)


def write_text(path, text):
    write_bytes(path, text.encode("utf-8"))


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=1, default=str))


def write_csv(path, df):
    """Write a DataFrame as UTF-8 CSV, atomically, without the index."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    write_text(path, buf.getvalue())


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_of(path)
    with open(t, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    replace(t, path)


def save_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = tmp_of(path)
    with open(t, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    replace(t, path)


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def seed_of(*parts):
    """Stable 32-bit seed from strings, e.g. seed_of(uid, version)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0xFFFFFFFF


def rng_of(*parts):
    return np.random.default_rng(seed_of(*parts))


def register(rel, description, script="", stage="", used_in=""):
    """Add or replace the row for results/<rel> in results/INDEX.csv."""
    fields = ["path", "description", "rows", "script", "script_sha256", "date", "stage", "used_in"]
    full = C.RESULTS / rel
    rows = ""
    if full.suffix == ".csv":
        with open(full, encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
    script_path = Path(script) if script else None
    entry = {"path": str(rel).replace(os.sep, "/"), "description": description, "rows": rows,
             "script": script_path.name if script_path and script_path.is_file() else script,
             "script_sha256": sha256_file(script_path) if script_path and script_path.is_file() else "",
             "date": dt.date.fromtimestamp(full.stat().st_mtime).isoformat(), "stage": stage, "used_in": used_in}
    index = C.RESULTS / "INDEX.csv"
    table = []
    if index.is_file():
        with open(index, encoding="utf-8", newline="") as f:
            table = [r for r in csv.DictReader(f) if r["path"] != entry["path"]]
    table.append(entry)
    table.sort(key=lambda r: r["path"])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    write_text(index, buf.getvalue())


def log_run(stage, step, started, status, note=""):
    """Append one line to results/01_meta/run_log.csv."""
    path = C.META / "run_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    gpu = ""
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["started", "finished", "stage", "step", "status", "host", "platform", "gpu", "note"])
        w.writerow([started, now(), stage, step, status, socket.gethostname(),
                    f"{platform.system()} {platform.release()}, Python {sys.version.split()[0]}", gpu, note])
