#!/usr/bin/env bash
# Throughput smoke test: N copies of the check job (10 epochs) at once on the GPU; optional torch.compile.
cd /workspace/suarahutan
EP=10
run_set() {  # label N [compile]
  local label=$1 n=$2 comp=${3:-}
  local t0=$(date +%s.%N)
  for i in $(seq 1 "$n"); do
    SH_COMPILE=$comp ./code/run.sh cmd cnn-check --run "smoke_${label}_$i" --epochs $EP --stop-after 0 --device cuda > "logs/smoke_${label}_$i.log" 2>&1 &
  done
  local peak=0
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -gt "$peak" ] && peak=$m
    sleep 1
  done
  wait
  local t1=$(date +%s.%N)
  echo "$label n=$n compile=${comp:-0} wall_s=$(echo "$t1 - $t0" | bc) peak_mem_mb=$peak"
}
run_set n1 1
run_set n2 2
run_set n4 4
run_set n6 6
run_set c1 1 1
