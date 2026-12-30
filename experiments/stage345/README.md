# Stage 345 — Share the quantized activation

All arms precompute the fixed projection scale and remove runtime range assertions from the timed loop. Stage 346 checks the resulting projection against the original. Duplicate quantizes again for the native selector. Shared passes the same signed activation codes to projection and selection. Dense runs without the selector. Follow Stage 341 with all six orders of these three arms.

An initial run allocated no cache for the two new method names. Cross-checking scan counts caught this. The table contains only the corrected rerun. Every non-dense sample has a successful skip and both methods agree position by position. The continuation checker matches per-window skip totals to Stage 346.

Mode | Dense ms | Duplicate ms | Shared ms | Paired shared/dense | Paired shared/duplicate head time
--- | --- | --- | --- | --- | ---
Reference | 17.592 | 18.127 | 17.235 | 0.9919 | 0.8676
Greedy | 18.088 | 18.497 | 18.106 | 0.9956 | 0.8725
Full3 | 18.549 | 19.357 | 19.485 | 1.0290 | 0.9111

Ratios are medians of within-prompt, within-repetition ratios. They can differ from ratios of marginal medians. Sharing reduces the median paired head cost against duplication by 8.9–13.2%. Whole-rollout comparisons with dense are close and direction varies across modes. These timings do not establish a consistent end-to-end advantage.

```bash
source ../stage34/env.sh
python shared345.py
python ../stage341/report.py
```
