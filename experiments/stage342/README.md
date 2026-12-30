# Stage 342 — Actual full-scan bypass on CPU

Use the Stage 341 KV timing protocol. Dense takes argmax without maintaining top 33. On a miss the other paths store unmasked top 32 IDs and rank-33 cutoff, then choose the masked winner. On a hit they score only the 32 cached IDs and bypass the dense kernel. Final checks only the last bound. Prefix evaluates the four Stage 279 bounds on already computed candidate scores, so this implementation never saves candidate arithmetic by stopping early. Compare every predicted token against dense.

Mode | Dense ms | Final ms | Prefix ms | Scans skipped per 512
--- | --- | --- | --- | ---
Reference | 23.696 | 27.322 | 27.440 | 264
Greedy | 24.300 | 26.846 | 26.980 | 405
Full3 | 24.414 | 29.061 | 29.620 | 177

Final and prefix agree on skip positions. Even at 405 skips the greedy final path takes 1.079 times dense by median paired ratio. Python dispatch, tag selection, bounds and cache updates remain in the timing.

```bash
source ../stage34/env.sh
python skip342.py
python ../stage341/report.py
```
