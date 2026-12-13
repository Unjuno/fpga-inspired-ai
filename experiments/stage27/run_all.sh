#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
for base in 2701 2704; do
  pids=()
  for core in 0 1 2; do
    seed=$((base+core))
    (taskset -c "$core" python bench.py "$seed" > "seed_${seed}.log" 2>&1; echo $? > "exit_${seed}") &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  for core in 0 1 2; do seed=$((base+core)); test "$(cat "exit_${seed}")" = 0 || exit 1; done
  echo "wave $base completed"
done
