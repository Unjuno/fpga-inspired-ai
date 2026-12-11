#!/bin/bash
set -e
cd "$(dirname "$0")"
for seed in 1101 1102 1103; do python experiment.py $seed > run_$seed.log 2>&1; done
