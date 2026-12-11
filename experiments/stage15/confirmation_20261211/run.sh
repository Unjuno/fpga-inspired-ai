#!/bin/sh
set -eu
cd "$(dirname "$0")"
taskset -c "${CPU_ID:-0}" python -u experiment.py --sizes 168 288 --seeds 1501 1502 1503
