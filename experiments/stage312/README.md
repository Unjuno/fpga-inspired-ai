# Stage 312 — Transfer by search budget

At each proposal count take the earliest Stage 311 calibration maximum so far per method and start. Replay each on the previously studied Stage 307 documents with head 116. Means over 12 starts count skipped scans out of 30,816 positions each. The initial evaluation is additional to the proposal count.

Proposals | Random | Greedy | Anneal | Reheat
--- | --- | --- | --- | ---
0 | 16776.58 | 16776.58 | 16776.58 | 16776.58
16 | 16889.42 | 16874.17 | 16870.25 | 16876.83
32 | 16896.50 | 16900.33 | 16897.92 | 16906.33
64 | 16907.67 | 16915.58 | 16912.50 | 16908.00
96 | 16910.50 | 16920.50 | 16921.58 | 16914.58

At 96 proposals annealing beats greedy on six starts and loses on six. Random leads at 16. These comparisons share prompts and a single head. The report prints calibration mean, transfer mean and wins, ties and losses against greedy.

```bash
source ../stage34/env.sh
python budgets312.py
python report.py
```
