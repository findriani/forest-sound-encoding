"""Stage 3 queue: a supervisor runs worker processes that take jobs from job_list.csv.

Job state lives in runs/<job_id>/: done.json (finished), claim.json (running), fail_<n>.txt
(errors). A job that failed twice is skipped. The supervisor resets claims when it starts, so
only one pod may run the queue at a time. When a worker process ends, the supervisor releases
any claim that process still holds (a killed worker never reaches its own clean-up), records
an abnormal end as a failure of that job, and only then starts a replacement worker."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback

from . import config as C
from . import jobs as J
from .common import log_run, now, write_json

MAX_FAILS = 2


def state(job_id):
    d = C.RUNS / job_id
    if (d / "done.json").is_file():
        return "done"
    if (d / "claim.json").is_file():
        return "running"
    if len(list(d.glob("fail_*.txt"))) >= MAX_FAILS:
        return "failed"
    return "pending"


def claim(job_id, wid):
    d = C.RUNS / job_id
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / "claim.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"worker": wid, "pid": os.getpid(), "host": socket.gethostname(), "claimed": now(), "seen": now()}, f)
    return True


def next_job(table, wid):
    """Claim the first pending job whose dependencies are done. Returns (job, waiting)."""
    states = {j: state(j) for j in table.job_id}
    waiting = False
    for job in table.to_dict("records"):
        if states[job["job_id"]] != "pending":
            continue
        deps = [d for d in job["depends_on"].split(";") if d]
        if any(states.get(d) == "failed" for d in deps):
            continue
        if all(states.get(d) == "done" for d in deps):
            if claim(job["job_id"], wid):
                return job, False
        else:
            waiting = True
    waiting |= any(s == "running" for s in states.values())
    return None, waiting


def run_job(job, wid, device):
    d = C.RUNS / job["job_id"]

    def heartbeat(**info):
        path = d / "claim.json"
        try:
            c = json.loads(path.read_text())
            c.update(seen=now(), **info)
            write_json(path, c)
        except Exception:
            pass

    if job["kind"] == "clap":
        from . import clap_embed
        # Skipped when every version is already packed (on 1 Nov 2026 this was done in Stage 1, on the
        # GPU pod; the 48 kHz chunks that packing needs were then deleted)
        if not (C.EMB / "packed_all.json").is_file():
            clap_embed.run(None, device=device)
            clap_embed.pack(None)
        write_json(d / "done.json", {"job_id": job["job_id"], "finished": now(), "best_epoch": None})
    else:
        from .cnn import Job
        Job(job, device, heartbeat).run()


def worker(wid, device=None):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    table = J.load()
    print(f"[{now()}] worker {wid} started on {device}", flush=True)
    while True:
        job, waiting = next_job(table, wid)
        if job is None:
            if waiting:
                time.sleep(20)
                continue
            print(f"[{now()}] worker {wid}: no jobs left", flush=True)
            return
        d = C.RUNS / job["job_id"]
        t0 = time.time()
        print(f"[{now()}] worker {wid}: start {job['job_id']}", flush=True)
        try:
            run_job(job, wid, device)
            print(f"[{now()}] worker {wid}: done {job['job_id']} in {time.time() - t0:.0f} s", flush=True)
        except (KeyboardInterrupt, SystemExit):
            print(f"[{now()}] worker {wid}: stopped during {job['job_id']} (resumes on restart)", flush=True)
            raise
        except Exception as e:
            n = len(list(d.glob("fail_*.txt"))) + 1
            (d / f"fail_{n}.txt").write_text(f"{now()} worker {wid}\n{traceback.format_exc()}", encoding="utf-8")
            print(f"[{now()}] worker {wid}: FAILED {job['job_id']} ({type(e).__name__}); see {d}", flush=True)
        finally:
            (d / "claim.json").unlink(missing_ok=True)


def summary():
    table = J.load()
    states = {j: state(j) for j in table.job_id}
    counts = {s: sum(v == s for v in states.values()) for s in ["done", "running", "pending", "failed"]}
    secs = []
    for j, s in states.items():
        if s == "done" and j.startswith("cnn"):
            secs.append(json.loads((C.RUNS / j / "done.json").read_text()).get("seconds", 0))
    return table, states, counts, secs


def status(workers=None):
    table, states, counts, secs = summary()
    lines = [f"Stage 3 status at {now()}", f"jobs: {len(table)} | " + " | ".join(f"{k} {v}" for k, v in counts.items())]
    left = sum(1 for j, s in states.items() if s in ("pending", "running") and j.startswith("cnn"))
    if secs:
        w = workers or max(1, counts["running"])
        lines.append(f"CNN jobs: mean {sum(secs) / len(secs):.0f} s each; about {left * sum(secs) / len(secs) / w / 60:.0f} "
                     f"min left with {w} running at once")
    for j, s in states.items():
        if s == "running":
            try:
                c = json.loads((C.RUNS / j / "claim.json").read_text())
                lines.append(f"  running {j}: worker {c.get('worker')}, epoch {c.get('epoch', '-')}/{c.get('epochs', '-')}, "
                             f"last seen {c.get('seen')}")
            except Exception:
                lines.append(f"  running {j}")
    for j, s in states.items():
        fails = sorted((C.RUNS / j).glob("fail_*.txt")) if (C.RUNS / j).is_dir() else []
        if fails:
            last = fails[-1].read_text(encoding="utf-8").strip().splitlines()[-1]
            lines.append(f"  {'FAILED' if s == 'failed' else 'error'} {j} ({len(fails)}x): {last}")
    text = "\n".join(lines)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    write_json(C.LOGS / "status.json", {"time": now(), **counts, "states": states})
    print(text, flush=True)
    return counts


def stop_pod():
    pod = os.environ.get("RUNPOD_POD_ID")
    tool = shutil.which("runpodctl")
    if not pod or not tool:
        print(f"[{now()}] not on RunPod (or runpodctl missing): pod not stopped", flush=True)
        return
    print(f"[{now()}] stopping pod {pod}", flush=True)
    subprocess.run([tool, "stop", "pod", pod], check=False)


def release(wid, code):
    """Remove the claims held by worker `wid`, whose process has ended. An abnormal end (killed, or a
    crash that skipped the worker's own error handling) counts as one failure of the job, so a job
    that keeps killing its worker is skipped after MAX_FAILS attempts. Claims are matched by worker
    id, not process id (on Windows a venv's python.exe starts the worker as a child process); worker
    ids are unique among the supervisor's live workers, whose claims are kept."""
    released = []
    for path in C.RUNS.glob("*/claim.json"):
        try:
            c = json.loads(path.read_text())
        except Exception:
            continue
        if c.get("worker") != wid:
            continue
        d = path.parent
        if code != 0:
            n = len(list(d.glob("fail_*.txt"))) + 1
            (d / f"fail_{n}.txt").write_text(
                f"{now()} worker {wid}\nworker process ended with exit code {code} while running this job, "
                f"without reaching its own error handling (killed, or a hard crash); last heartbeat {c.get('seen')}, "
                f"epoch {c.get('epoch', '-')}\n", encoding="utf-8")
        path.unlink(missing_ok=True)
        released.append(d.name)
    return released


def supervise(n_workers, stop=False, idle_minutes=30, device=None, restarts=5):
    started = now()
    poll = float(os.environ.get("SH_POLL_S", 30))
    C.RUNS.mkdir(parents=True, exist_ok=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    for c in C.RUNS.glob("*/claim.json"):
        c.unlink()
    env = dict(os.environ)
    code_dir = str(C.PROJECT / "code")
    env["PYTHONPATH"] = code_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    procs, tries = {}, {}

    def start(k):
        log = open(C.LOGS / f"worker_{k}.log", "a", encoding="utf-8")
        cmd = [sys.executable, "-m", "suarahutan", "worker", "--id", str(k)] + (["--device", device] if device else [])
        procs[k] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
        tries[k] = tries.get(k, 0) + 1

    for k in range(n_workers):
        start(k)
    print(f"[{now()}] supervisor: {n_workers} workers started", flush=True)
    last_done, last_progress, reason = None, time.time(), "queue finished"
    try:
        while procs:
            time.sleep(poll)
            for k, (p, log) in list(procs.items()):
                code = p.poll()
                if code is None:
                    continue
                log.close()
                del procs[k]
                for j in release(k, code):
                    print(f"[{now()}] worker {k} ended (exit code {code}) while holding {j}; claim released"
                          + (", counted as a failure" if code != 0 else ""), flush=True)
                if code != 0 and tries[k] <= restarts:
                    print(f"[{now()}] worker {k} exited with {code}; restarting", flush=True)
                    start(k)
            done = sorted(C.RUNS.glob("*/done.json"))
            if len(done) != last_done:
                last_done, last_progress = len(done), time.time()
            if time.time() - last_progress > idle_minutes * 60:
                reason = f"no job finished for {idle_minutes} minutes"
                break
            status(n_workers)
    finally:
        for k, (p, log) in procs.items():
            p.terminate()
            log.close()
    counts = status(n_workers)
    print(f"[{now()}] supervisor finished: {reason}", flush=True)
    try:
        from . import collect
        collect.run()
    except Exception:
        traceback.print_exc()
    log_run("stage3", "supervise", started, "ok" if counts["failed"] == 0 and reason == "queue finished" else "check",
            f"{reason}; {counts}")
    if stop:
        stop_pod()
