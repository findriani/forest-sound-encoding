"""ResNet-18 on log-mel spectrograms: one training job with checkpoint and resume.

All training data sit in device memory; batches are drawn by indexing, so the CPU does no work
during training. A checkpoint is written at the end of an epoch when ckpt_every_s has passed;
a restarted job continues from it with the same random-number states."""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from . import folds as F
from .common import now, save_npz, write_csv, write_json, write_text

import pandas as pd


def build_model(n_classes, seed, pretrained=True):
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    w = m.conv1.weight.detach().sum(1, keepdim=True)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        m.conv1.weight.copy_(w)
    torch.manual_seed(seed)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def feature_rows(ds, version, uids):
    ids = (C.FEAT / f"logmel_{ds}_{version}.uids.txt").read_text().split()
    pos = {u: i for i, u in enumerate(ids)}
    arr = np.load(C.FEAT / f"logmel_{ds}_{version}.npy", mmap_mode="r")
    return torch.from_numpy(np.ascontiguousarray(arr[[pos[u] for u in uids]]))


def available(ds, version):
    return set((C.FEAT / f"logmel_{ds}_{version}.uids.txt").read_text().split())


def splits(job):
    """Return (classes, train uids, val uids, test dataset, test uids) for a job row."""
    f = F.load()
    if job["task"] == "audit26":
        classes, col, prefix = C.CLASSES26, "fold_audit", "audit"
    else:
        classes, col, prefix = C.CLASSES24, "fold_main", "main"
    have = available("fsc22", job["train_version"])
    d = f[f[col].notna() & f.uid.isin(have)]
    if job["kind"] == "cnn_final":
        esc = f[f.esc_use & f.uid.isin(available("esc50", "ref"))]
        return classes, d, d.iloc[:0], "esc50", esc
    k = int(job["fold"])
    rest = d[d[col] != k]
    return classes, rest[~rest[f"val_{prefix}_{k}"]], rest[rest[f"val_{prefix}_{k}"]], "fsc22", d[d[col] == k]


def macro_f1(y, p, n):
    present = np.unique(y)
    tp = np.bincount(y[y == p], minlength=n)[present]
    pred = np.bincount(p, minlength=n)[present]
    true = np.bincount(y, minlength=n)[present]
    return float(np.mean(2 * tp / np.maximum(pred + true, 1)))


class Job:
    def __init__(self, job, device, heartbeat=None, out=None, epochs=None, stop_after=None, ckpt_every=None):
        self.job, self.device, self.heartbeat = job, torch.device(device), heartbeat or (lambda **_: None)
        self.out = out or C.RUNS / job["job_id"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.ckpt = self.out / "checkpoint.pt"
        self.cuda = self.device.type == "cuda"
        self.epochs = epochs if epochs is not None else int(os.environ.get("SH_TEST_EPOCHS", C.CNN["epochs"]))
        self.stop_after = stop_after if stop_after is not None else int(os.environ.get("SH_TEST_STOP_AFTER_EPOCH", 0))
        self.ckpt_every = ckpt_every if ckpt_every is not None else float(
            os.environ.get("SH_CKPT_EVERY_S", C.CNN["ckpt_every_s"]))

    def to_dev(self, x):
        return x.to(self.device, non_blocking=True)

    def batch_logits(self, model, x, amp=True):
        x = ((x.float() - self.mu) / self.sd).unsqueeze(1)
        if self.cuda:
            x = x.contiguous(memory_format=torch.channels_last)
            if amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(x).float()
        return model(x)

    @torch.no_grad()
    def predict(self, model, x, bs=128):
        """Logits in float32 without bf16 autocast, so close classes are not rounded into ties."""
        model.eval()
        return torch.cat([self.batch_logits(model, self.to_dev(x[s:s + bs]), amp=False)
                          for s in range(0, len(x), bs)])

    def run(self):
        job, t_start = self.job, time.time()
        seed = int(job["seed"])
        classes, tr, va, test_ds, te = splits(job)
        n_cls = len(classes)
        cmap = {c: i for i, c in enumerate(classes)}
        v_train = job["train_version"]
        x_tr = self.to_dev(feature_rows("fsc22", v_train, list(tr.uid)))
        y_tr = torch.tensor(tr.cls.map(cmap).to_numpy(), device=self.device)
        x_va = self.to_dev(feature_rows("fsc22", v_train, list(va.uid))) if len(va) else None
        y_va = va.cls.map(cmap).to_numpy()
        self.mu = x_tr.float().mean(dim=(0, 2), keepdim=True)
        self.sd = x_tr.float().std(dim=(0, 2), keepdim=True).clamp_min(1e-3)

        if job["kind"] == "cnn_final":
            best = [json.loads((C.RUNS / d / "done.json").read_text())["best_epoch"]
                    for d in job["depends_on"].split(";")]
            epochs = int(np.median(best))
        else:
            epochs = self.epochs
        if self.cuda:
            torch.backends.cudnn.benchmark = True
        model = build_model(n_cls, seed).to(self.device)
        if self.cuda:
            model = model.to(memory_format=torch.channels_last)
        opt = torch.optim.Adam(model.parameters(), lr=C.CNN["lr"])
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(seed)
        state = {"epoch": 0, "history": [], "best_state": None, "best_epoch": 0, "best_f1": -1.0}
        if self.ckpt.is_file():
            # Load on the CPU: the random-number states must stay CPU tensors. Model and optimiser
            # states are copied to the device by load_state_dict.
            ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            gen.set_state(ck["gen"])
            torch.set_rng_state(ck["torch_rng"])
            state = ck["state"]
            print(f"[{now()}] {job['job_id']}: resumed after epoch {state['epoch']}", flush=True)
        step = model if not os.environ.get("SH_COMPILE") else torch.compile(model)
        last_save = time.time()
        stop_after = self.stop_after

        for epoch in range(state["epoch"] + 1, epochs + 1):
            t0 = time.time()
            model.train()
            perm = torch.randperm(len(tr), generator=gen)
            batches = list(torch.split(perm, C.CNN["batch"]))
            if len(batches) > 1 and len(batches[-1]) == 1:
                batches[-2:] = [torch.cat(batches[-2:])]
            total = 0.0
            for idx in batches:
                idx = idx.to(self.device)
                loss = loss_fn(self.batch_logits(step, x_tr[idx]), y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            row = {"epoch": epoch, "train_loss": total / len(tr), "seconds": time.time() - t0}
            if x_va is not None:
                logits = self.predict(model, x_va)
                p = logits.argmax(1).cpu().numpy()
                row.update(val_loss=float(loss_fn(logits, torch.tensor(y_va, device=self.device)).item()),
                           val_macro_f1=macro_f1(y_va, p, n_cls), val_accuracy=float(np.mean(p == y_va)))
                better = row["val_macro_f1"] > state["best_f1"]
            else:
                better = epoch == epochs
            if better:
                state.update(best_f1=row.get("val_macro_f1", np.nan), best_epoch=epoch,
                             best_state={k: v.detach().clone() for k, v in model.state_dict().items()})
            state["history"].append(row)
            state["epoch"] = epoch
            self.heartbeat(epoch=epoch, epochs=epochs)
            if epoch < epochs and (time.time() - last_save >= self.ckpt_every or epoch == stop_after):
                tmp = self.ckpt.with_name(f".checkpoint.{os.getpid()}.tmp")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                            "torch_rng": torch.get_rng_state(), "state": state}, tmp)
                os.replace(tmp, self.ckpt)
                last_save = time.time()
            if epoch == stop_after:
                raise SystemExit(f"test stop after epoch {epoch}")

        model.load_state_dict(state["best_state"])
        preds = {"uids": te.uid.to_numpy().astype(str)}
        y_te = te.cls.map(cmap)
        for v in job["test_versions"].split(";"):
            if not (C.FEAT / f"logmel_{test_ds}_{v}.uids.txt").is_file() or not set(te.uid) <= available(test_ds, v):
                continue
            preds[v] = self.predict(model, feature_rows(test_ds, v, list(te.uid))).cpu().numpy()
        save_npz(self.out / "preds.npz", **preds)
        write_csv(self.out / "log.csv", pd.DataFrame(state["history"]))
        torch.save({"state": {k: v.half() for k, v in state["best_state"].items()}, "mu": self.mu.cpu(),
                    "sd": self.sd.cpu(), "classes": classes}, self.out / "weights_fp16.pt")
        ref_acc = float(np.mean(preds["ref"].argmax(1) == y_te.to_numpy())) if "ref" in preds and len(te) else np.nan
        write_json(self.out / "done.json", {
            "job_id": job["job_id"], "best_epoch": state["best_epoch"], "best_val_macro_f1": state["best_f1"],
            "epochs_run": state["epoch"], "epochs_planned": epochs, "n_train": len(tr), "n_val": len(va),
            "n_test": len(te), "test_versions": [k for k in preds if k != "uids"], "test_ref_accuracy": ref_acc,
            "seconds": time.time() - t_start, "finished": now(), "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.cuda else ""})
        if self.ckpt.is_file():
            self.ckpt.unlink()
        return state["best_epoch"]


CHECK_JOB = "cnn_main_ref_s1_f0"


def check_run(name, device, epochs, stop_after):
    """One run of the check job in this process (`check` starts each run as a new process)."""
    from . import jobs as J
    job = {**J.load().set_index("job_id").loc[CHECK_JOB].to_dict(), "job_id": CHECK_JOB}
    Job(job, device, out=C.ROOT / "checks" / "cnn" / name, epochs=epochs, stop_after=stop_after, ckpt_every=0).run()


def check(device=None, epochs=3):
    """Stop-and-restart check on the training device (start of Stage 3 on the GPU; the laptop test on CPU).

    One CNN fold is stopped after epoch 1 in its own process, restarted from its checkpoint in a new
    process, and run again without stopping. Hard checks: the stop leaves a checkpoint; the restart
    resumes after epoch 1 and finishes every epoch once; both runs save finite float32 logits for the
    same test versions; on CPU the two runs give the same logits. On a GPU, cuDNN kernels are not
    bit-for-bit repeatable, so agreement between the runs is logged, not required."""
    import shutil
    import subprocess
    import sys
    from .common import log_run, register
    started = now()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    base = C.ROOT / "checks" / "cnn"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(C.PROJECT / "code") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    lines = [f"CNN stop-and-restart check, {now()}, device {device}"
             + (f" ({torch.cuda.get_device_name(0)})" if device.startswith("cuda") else ""),
             f"job {CHECK_JOB}, {epochs} epochs, checkpoint after every epoch, each run in a new process"]
    ok = True

    def hard(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        lines.append(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    def child(name, stop):
        cmd = [sys.executable, "-m", "suarahutan", "cnn-check", "--run", name, "--epochs", str(epochs),
               "--stop-after", str(stop), "--device", device]
        t0 = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (base / f"{name}_stop{stop}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        return r.returncode, r.stdout + r.stderr, time.time() - t0

    stopped, straight = base / "stopped", base / "straight"
    code, out, secs = child("stopped", 1)
    hard("stop after epoch 1 leaves a checkpoint", code != 0 and (stopped / "checkpoint.pt").is_file()
         and "test stop after epoch 1" in out, f"exit code {code}, {secs:.0f} s")
    code, out, secs = child("stopped", 0)
    epochs_logged = list(pd.read_csv(stopped / "log.csv").epoch) if (stopped / "log.csv").is_file() else []
    hard("restart in a new process resumes from the checkpoint", code == 0 and "resumed after epoch 1" in out
         and epochs_logged == list(range(1, epochs + 1)) and (stopped / "done.json").is_file()
         and not (stopped / "checkpoint.pt").is_file(),
         f"exit code {code}, epochs logged {epochs_logged}, {secs:.0f} s" + ("" if code == 0 else
                                                                           f"; error: {out.strip()[-300:]}"))
    code, out, secs = child("straight", 0)
    hard("uninterrupted run", code == 0 and (straight / "done.json").is_file(), f"exit code {code}, {secs:.0f} s")
    if ok:
        a, b = np.load(stopped / "preds.npz"), np.load(straight / "preds.npz")
        vs = [k for k in a.files if k != "uids"]
        hard("logits saved as finite float32 for every test version", vs == [k for k in b.files if k != "uids"]
             and all(a[v].dtype == np.float32 and np.isfinite(a[v]).all() for v in vs), f"{len(vs)} versions")
        diff = max(float(np.abs(a[v] - b[v]).max()) for v in vs)
        agree = float(np.mean([np.mean(a[v].argmax(1) == b[v].argmax(1)) for v in vs]))
        if device == "cpu":
            hard("restarted and uninterrupted runs give the same logits (CPU)", diff < 1e-4,
                 f"largest difference {diff:.2e}")
        else:
            lines.append(f"[INFO] restarted against uninterrupted run: same predicted class for {agree:.1%} of "
                         f"clip-versions, largest logit difference {diff:.3g} (GPU kernels are not bit-repeatable)")
        la, lb = pd.read_csv(stopped / "log.csv"), pd.read_csv(straight / "log.csv")
        lines.append(f"[INFO] training loss by epoch, restarted: {[round(x, 4) for x in la.train_loss]}, "
                     f"uninterrupted: {[round(x, 4) for x in lb.train_loss]}")
        lines.append(f"[INFO] seconds per epoch (uninterrupted, one training alone): "
                     f"{[round(x, 1) for x in lb.seconds]}")
    lines += ["", "OVERALL: " + ("PASS" if ok else "FAIL")]
    tag = "gpu" if device.startswith("cuda") else "cpu"
    write_text(C.META / f"cnn_check_{tag}.txt", "\n".join(lines) + "\n")
    register(f"01_meta/cnn_check_{tag}.txt", f"CNN stop-and-restart check on {tag.upper()}: checkpoint, resume in a "
             "new process, comparison with an uninterrupted run, seconds per epoch", __file__, "stage3")
    log_run("stage3", f"cnn_check_{tag}", started, "ok" if ok else "failed", "")
    print("\n".join(lines), flush=True)
    if not ok:
        raise SystemExit(f"CNN check failed: see results/01_meta/cnn_check_{tag}.txt")
