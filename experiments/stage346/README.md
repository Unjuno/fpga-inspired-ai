# Stage 346 — Differential native replay

Use Stage 340 KV inputs and batch sizes. For all three heads and all 123 windows, independently compute the shared-byte projection and compare it to the checked Stage 189 routine. Run the native dense and cached paths at every position. Check both winner IDs and the cached skip flag against the Stage 340 trace. Feed native predictions back for greedy and full3. This audit performs additional dense work outside the timing experiments.

All 35,424 positions agree on winner and skip flag, with 20,191 certified skips. This covers the observed inputs and provides no universal proof for arbitrary heads or sequences.

```bash
source ../stage34/env.sh
for s in 116 117 118
do
    python check346.py "$s"
done
python check346.py
```
