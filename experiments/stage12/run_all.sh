#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for seed in 1101 1102 1103; do python -u -c "import experiment as e; e.model_main($seed)" | tee "model_${seed}.log"; done
for seed in 1201 1202 1203; do python -u stress.py attention "$seed"; done
python -u stress.py head
for rep in 1 2 3; do
 for method in dense sdpa row128 online128; do python stress.py memory attention "$method" "$rep"; done > "mem_attention_${rep}.jsonl"
 for method in dense vocab512 token64; do python stress.py memory head "$method" "$rep"; done > "mem_head_${rep}.jsonl"
done
python aggregate.py
