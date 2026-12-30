# Stage 317 — Transfer through successive passes

Use the Stage 312 replay routine with Stage 316 candidates. At each proposal budget transfer the earliest maximum calibration mask per method and start to the previously studied Stage 307 corpus. Means over 12 paired starts count skipped scans out of 30,816 positions on head 116.

Proposals | Walk | Lock | Rollback | Both | Hill
--- | --- | --- | --- | --- | ---
0 | 16776.58 | 16776.58 | 16776.58 | 16776.58 | 16776.58
16 | 16867.50 | 16873.00 | 16867.50 | 16873.00 | 16865.50
32 | 16885.25 | 16906.25 | 16885.25 | 16906.25 | 16889.25
64 | 16912.00 | 16917.75 | 16907.08 | 16910.25 | 16911.58
96 | 16918.00 | 16917.33 | 16917.25 | 16916.75 | 16917.33

Lock leads walk by 21 skips after the first pass. That advantage disappears by the third. Rollback changes only subsequent passes so the first three rows have matched pairs by construction. The report prints mean calibration and transfer counts and paired wins, ties and losses against hill.

```bash
source ../stage34/env.sh
python transfer317.py
python report.py
```
