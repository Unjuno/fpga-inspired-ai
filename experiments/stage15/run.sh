#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for seed in 1501 1502 1503; do
 python progressive.py 168 3 "$seed" | tee "run_168_${seed}.log"
done
for seed in 1501 1502; do
 python progressive.py 288 6 "$seed" --modes dense narrow | tee "run_288_${seed}_a.log"
 python progressive.py 288 6 "$seed" --modes mapped oneshot | tee "run_288_${seed}_b.log"
 python progressive.py 288 6 "$seed" --modes progressive adaptive | tee "run_288_${seed}_c.log"
done
python summarize.py
