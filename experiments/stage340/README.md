# Stage 340 — Cached decoding and exact replay

Use Transformer A, 123 Stage 329 windows, integer heads 116–118 and pressure-40 mask 2745410467. Predict from 64 tokens, then feed 31 more tokens. Compare full-prefix recomputation to a preallocated per-layer key/value cache with matching rotary offsets. Batch sizes are 64 and 59. The Stage 283 verifier computes dense scores and tests the Stage 279 checkpoints at every eligible position.

Mode | Positions per path | Changed IDs | Target matches | Skips | Scoring proxy
--- | --- | --- | --- | --- | ---
Reference | 11808 | 0 | 3067 | 5963 | 19474352
Greedy | 11808 | 0 | 2084 | 9865 | 6954720
Full3 | 11808 | 0 | 1302 | 4363 | 24383886

The recorded counts, winners and costs agree at every position across paths. This does not imply bitwise equality of hidden states. Only reference feeds ground truth. Greedy and full3 feed predictions and full3 suppresses repeated generated trigrams. Proxy charges 2944 per full scan, eight per candidate and five per check.

```bash
source ../stage34/env.sh
for s in 116 117 118
do
    python decode340.py "$s"
done
python decode340.py
python report.py
```
