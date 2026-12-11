#!/bin/bash
set -e
cd "$(dirname "$0")"
python audit.py transfer > transfer.log
python audit.py domain > domain.log
: > memory.jsonl
for seed in 1101 1102 1103; do
 for method in dense dense_stream integrated_stream; do
  python audit.py memory "$method" "$seed" >> memory.jsonl
 done
done
