# Stage 309 — Search rank transfer

After freezing Stage 307 choices, replay the entire Stage 306 bank on Stage 307 text using only head 116. Check the starting mask per window against the original cache. The continuation checker also compares the selected masks against Stage 307 by mode. Do not use these results to select a new policy on the same split.

Metric | Spearman correlation | First calibration winner | Held-out skips | Strictly better candidates | Held-out maximum
--- | --- | --- | --- | --- | ---
Reference | 0.571 | 505 | 5038 | 15 | 5056
Greedy | 0.568 | 329 | 8146 | 4 | 8152
Full3 | 0.841 | 18 | 3743 | 30 | 3749
Total | 0.779 | 329 | 16900 | 35 | 16938

Aggregate ranks transfer better than the identity of the winner. Within the single-swap group the greedy correlation is only 0.055. Candidates share masks or threshold values in part and scores have ties. Correlations use average ranks and describe this finite bank.

Run here with NumPy 2 and SciPy.

```bash
source ../stage34/env.sh
python audit309.py
python report.py
```
