# Stage 326 — Transfer versus coarse search duration

Replay Stage 325 incumbents at Stage 322 budgets on the same Stage 307 text, head 116. Report mean skips out of 30,816 positions over 12 starts at 96 proposals. Comparisons use the paired hill control from Stage 322. The report checks final eight-round results against Stage 322.

Grouping | Rounds per coarse level | Mean skips | Difference vs hill | Wins / ties / losses
--- | --- | --- | --- | ---
similar | 1 | 16919.00 | 1.67 | 8 / 0 / 4
similar | 2 | 16923.75 | 6.42 | 9 / 0 / 3
similar | 4 | 16916.25 | −1.08 | 3 / 2 / 7
similar | 8 | 16913.25 | −4.08 | 5 / 1 / 6
distant | 1 | 16917.75 | 0.42 | 7 / 0 / 5
distant | 2 | 16918.75 | 1.42 | 7 / 0 / 5
distant | 4 | 16923.17 | 5.83 | 9 / 0 / 3
distant | 8 | 16923.67 | 6.33 | 9 / 0 / 3

Similar peaks at two rounds and distant at eight. The top two means differ by one skip summed across twelve starts. The split was already inspected, so these rankings are exploratory.

```bash
source ../stage34/env.sh
python transfer326.py
python report.py
```
