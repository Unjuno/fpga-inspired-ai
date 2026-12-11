#!/bin/bash
set -e
cd "$(dirname "$0")"
for s in 1401 1402 1403; do python scale.py 168 3 "$s" 96 24; done
for s in 1401 1402; do python scale.py 288 6 "$s" 96 24; done
python scale.py 456 6 1401 48 16 --pilot
python audit.py
