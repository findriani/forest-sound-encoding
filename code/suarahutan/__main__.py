"""Command line: python -m suarahutan <command>. See code/README.md for the order of commands."""
import argparse
import os
import platform
import subprocess
import sys

from . import config as C
from .common import log_run, now, register, write_text


def versions():
    lines = [f"# Software versions, {now()}", f"python {sys.version.split()[0]} ({platform.platform()})"]
    for mod in ["numpy", "scipy", "pandas", "sklearn", "soxr", "torch", "torchvision", "matplotlib", "laion_clap",
                "transformers", "librosa"]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", None)
            if ver is None:
                import importlib.metadata as md
                ver = md.version({"sklearn": "scikit-learn"}.get(mod, mod))
            lines.append(f"{mod} {ver}")
        except Exception as e:
            lines.append(f"{mod} not available ({type(e).__name__})")
    try:
        import torch
        lines.append(f"cuda {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}, "
                     f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    except Exception:
        pass
    out = subprocess.run([C.FFMPEG, "-hide_banner", "-version"], capture_output=True, text=True).stdout
    lines += ["", "ffmpeg -version:"] + out.strip().splitlines()[:3]
    enc = subprocess.run([C.FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    lines += [l.strip() for l in enc.splitlines() if "libmp3lame" in l or "libopus" in l or " flac " in l]
    lame = C.AUDIO / "fsc22" / "mp3_128"
    sample = next(lame.glob("*.mp3"), None) if lame.is_dir() else None
    if sample:
        b = sample.read_bytes()
        i = b.find(b"LAME")
        lines.append(f"LAME tag in encoded files: {b[i:i + 9].decode('latin-1') if i >= 0 else 'not found'}")
    path = C.META / f"software_versions_{platform.node()}.txt"
    write_text(path, "\n".join(lines) + "\n")
    register(f"01_meta/{path.name}", f"Software versions on {platform.node()}", __file__, "stage0/1")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(prog="suarahutan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    sub.add_parser("checksums")
    p = sub.add_parser("verify")
    p.add_argument("zips", nargs="+")
    sub.add_parser("versions")
    p = sub.add_parser("preprocess")
    p.add_argument("--workers", type=int, default=C.CPUS)
    p.add_argument("--chunks", default="")
    p = sub.add_parser("pack")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--accept-qc", default="", help="continue after failed quality checks; give the reason")
    sub.add_parser("qc-followup")
    p = sub.add_parser("clap-check")
    p.add_argument("--fake", action="store_true", help="test stand-in without laion_clap")
    p.add_argument("--device", default=None)
    p = sub.add_parser("cnn-check")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--run", default="", help=argparse.SUPPRESS)
    p.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)
    p = sub.add_parser("clap")
    p.add_argument("--versions", default="all", help="'ref' or 'all'")
    p.add_argument("--fake", action="store_true", help="test stand-in without laion_clap")
    p.add_argument("--device", default=None)
    p.add_argument("--partial", action="store_true")
    p = sub.add_parser("neardup")
    p.add_argument("--top", type=int, default=100)
    sub.add_parser("clean")
    sub.add_parser("listen")
    sub.add_parser("neardup-final")
    sub.add_parser("folds")
    sub.add_parser("jobs")
    p = sub.add_parser("worker")
    p.add_argument("--id", type=int, default=0)
    p.add_argument("--device", default=None)
    p = sub.add_parser("supervise")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stop-pod", action="store_true")
    p.add_argument("--idle-minutes", type=float, default=30)
    p.add_argument("--device", default=None)
    sub.add_parser("status")
    sub.add_parser("collect")
    p = sub.add_parser("clap-lr")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--no-leakage", action="store_true")
    p.add_argument("--partial", action="store_true", help="tests only: allow missing embeddings")
    p = sub.add_parser("analyse")
    p.add_argument("--no-bootstrap", action="store_true")
    p.add_argument("--partial", action="store_true", help="tests only: allow incomplete prediction coverage")
    p = sub.add_parser("fragility")
    p.add_argument("--boot", type=int, default=2000)
    sub.add_parser("figures")
    sub.add_parser("cnn-diagnostic")
    p = sub.add_parser("bootstrap-selftest")
    p.add_argument("--out", default=str(C.RESULTS / "06_metrics"))
    p = sub.add_parser("stage1")
    p.add_argument("--workers", type=int, default=C.CPUS)
    a = ap.parse_args()

    if a.cmd == "manifest":
        from . import manifest
        manifest.build()
    elif a.cmd == "checksums":
        from . import manifest
        manifest.checksums()
    elif a.cmd == "verify":
        from . import manifest
        manifest.verify(a.zips)
    elif a.cmd == "versions":
        versions()
    elif a.cmd == "preprocess":
        from . import preprocess
        preprocess.run(a.workers, [c for c in a.chunks.split(",") if c] or None)
    elif a.cmd == "pack":
        from . import preprocess
        preprocess.pack(a.partial, a.accept_qc)
    elif a.cmd == "qc-followup":
        from . import qc_followup
        qc_followup.run()
    elif a.cmd == "clap-check":
        from . import clap_embed
        clap_embed.check(a.fake, a.device)
    elif a.cmd == "cnn-check":
        from . import cnn
        if a.run:
            cnn.check_run(a.run, a.device, a.epochs, a.stop_after)
        else:
            cnn.check(a.device, a.epochs)
    elif a.cmd == "clap":
        from . import clap_embed
        vs = None if a.versions == "all" else a.versions.split(",")
        clap_embed.run(vs, fake=a.fake, device=a.device, partial=a.partial)
        clap_embed.pack(vs, partial=a.partial)
    elif a.cmd == "neardup":
        from . import clap_embed
        clap_embed.near_duplicates(a.top)
    elif a.cmd == "clean":
        from . import clap_embed
        clap_embed.clean()
    elif a.cmd == "listen":
        from . import listen
        listen.build()
    elif a.cmd == "neardup-final":
        from . import neardup_final
        neardup_final.run()
    elif a.cmd == "folds":
        from . import folds
        folds.build()
    elif a.cmd == "jobs":
        from . import jobs
        jobs.build()
    elif a.cmd == "worker":
        from . import runner
        runner.worker(a.id, a.device)
    elif a.cmd == "supervise":
        from . import runner
        runner.supervise(a.workers, a.stop_pod, a.idle_minutes, a.device)
    elif a.cmd == "status":
        from . import runner
        runner.status()
    elif a.cmd == "collect":
        from . import collect
        collect.run()
    elif a.cmd == "clap-lr":
        from . import clap_lr
        clap_lr.run(a.jobs, not a.no_leakage, a.partial)
    elif a.cmd == "analyse":
        from . import analysis
        analysis.run(not a.no_bootstrap, a.partial)
    elif a.cmd == "fragility":
        from . import fragility
        fragility.run(a.boot)
    elif a.cmd == "figures":
        from . import figures
        figures.run()
    elif a.cmd == "cnn-diagnostic":
        from . import cnn_diag
        cnn_diag.run()
    elif a.cmd == "bootstrap-selftest":
        from pathlib import Path
        from . import stats
        Path(a.out).mkdir(parents=True, exist_ok=True)
        stats.selftest(Path(a.out))
    elif a.cmd == "stage1":
        from . import clap_embed, preprocess
        started = now()
        versions()
        preprocess.run(a.workers)
        preprocess.pack()
        clap_embed.check()
        clap_embed.run(["ref"])
        clap_embed.pack(["ref"])
        clap_embed.near_duplicates()
        log_run("stage1", "stage1 (all steps)", started, "ok")


if __name__ == "__main__":
    main()
