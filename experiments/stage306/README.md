# Stage 306 — Search by certified scan skips

Use Transformer A, head 116 and 64 Stage 124 windows sampled without replacement with NumPy seed 306. Each mode has 2048 scored positions. Maximize the sum of certified skips across reference, greedy and full3 feedback. All candidates promote 16 of 32 channels from floor2 to floor4. Mask bit i promotes channel 3i.

Group | Candidates | First maximum ID | Skips
--- | --- | --- | ---
Stage 301 floorchannel | 1 | 0 | 3474
One high/low exchange | 256 | 98 | 3497
Four of eight lanes | 70 | 270 | 3507
Random subsets, seed 3061 | 256 | 329 | 3510

The dense trajectory is independent of successful certificates. Record final-prefix success against each earlier position as a hypothetical anchor and assert every success returns the dense winner. Replay each mask with packed XOR and population counts, four most recent full scans first, newest tie break. Empty slots duplicate the oldest valid anchor. Only failures insert. This reproduces skip counts, omitting early-prefix costs. The starting allocation is checked window by window against Stage 283. Stage 307 checks the selected totals with the original cache.

Run here with NumPy 2 and the Stage 34 environment.

```bash
source ../stage34/env.sh
python search306.py
```
