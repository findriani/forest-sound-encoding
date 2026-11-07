#!/usr/bin/env bash
# Start or resume a stage on the pod inside tmux, so it keeps running when the laptop
# disconnects; or print the status. Running the same command again resumes the work.
# Usage: ./run.sh test [cuda|cpu] | stage1 | cnn-check | stage3 [workers] | status | attach [stage1|stage3]
# stage3 starts only after cnn-check has passed on this GPU (results/01_meta/cnn_check_gpu.txt).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export SH_ROOT="${SH_ROOT:-/workspace/suarahutan}"
export SH_DATA="${SH_DATA:-$SH_ROOT/raw}"
export SH_RESULTS="${SH_RESULTS:-$SH_ROOT/results}"
export SH_FFMPEG="${SH_FFMPEG:-$SH_ROOT/cache/ffmpeg/ffmpeg}"
export SH_CLAP_CKPT="${SH_CLAP_CKPT:-$SH_ROOT/cache/630k-audioset-best.pt}"
export SH_TMP="${SH_TMP:-/tmp/suarahutan}"   # local disk: many small codec files
export TORCH_HOME="$SH_ROOT/cache/torch" HF_HOME="$SH_ROOT/cache/hf"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
# An SSH session does not inherit RunPod's variables; read them from the container's first process.
# RUNPOD_API_KEY is the key RunPod gives every pod (used by runpodctl for the self-stop); never printed.
for v in RUNPOD_POD_ID RUNPOD_CPU_COUNT RUNPOD_MEM_GB RUNPOD_DC_ID RUNPOD_GPU_NAME RUNPOD_API_KEY; do
  if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
    val="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p" | head -1)"
    [ -n "$val" ] && export "$v=$val"
  fi
done
PY="$SH_ROOT/env/venv/bin/python"
mkdir -p "$SH_ROOT/logs"

start() {
  local name=$1; shift
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "$name is already running. Watch it with: tmux attach -t $name (leave with Ctrl-b then d)"; exit 0
  fi
  # A tmux session starts with the tmux server's environment, not this shell's (if another session
  # is open, none of the variables above reach it). So the session re-enters run.sh, which sets them.
  tmux new-session -d -s "$name" "$HERE/run.sh fg $name '$*'"
  echo "Started $name in tmux; it keeps running if you disconnect."
  echo "Watch it with: tmux attach -t $name (leave with Ctrl-b then d). Progress: ./run.sh status"
}

case "${1:-}" in
  test) start test "$PY $HERE/tests/stage0_test.py $SH_ROOT/dryrun --fresh --real-clap --workers ${RUNPOD_CPU_COUNT:-8} --device ${2:-cuda}" ;;
  stage1) start stage1 "$PY -m suarahutan stage1" ;;
  cnn-check) "$PY" -m suarahutan cnn-check ;;
  stage3)
    if ! grep -q "OVERALL: PASS" "$SH_RESULTS/01_meta/cnn_check_gpu.txt" 2>/dev/null; then
      echo "Run ./run.sh cnn-check first; the queue starts only after it passes on the GPU."; exit 1
    fi
    start stage3 "$PY -m suarahutan supervise --workers ${2:-4} --stop-pod" ;;
  status) "$PY" -m suarahutan status ;;
  cmd) shift; "$PY" -m suarahutan "$@" ;;   # any single command in this environment, in the foreground
  fg) name=$2; shift 2; bash -c "$*" 2>&1 | tee -a "$SH_ROOT/logs/$name.log" ;;   # used by start() inside tmux
  attach) tmux attach -t "${2:-stage3}" ;;
  *) echo "usage: $0 test [cuda|cpu] | stage1 | cnn-check | stage3 [workers] | status | attach [stage1|stage3]"; exit 1 ;;
esac
