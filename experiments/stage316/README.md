# Stage 316 — Locked exchanges and best-prefix rollback

Apply Fiduccia–Mattheyses locking and prefix rollback to balanced pair exchanges in the style of Kernighan–Lin. Sample four distinct legal pairs per round and evaluate their actual certified skip counts using Stage 306 packed replay. Each pair exchanges one floor2 and one floor4 channel. No gain buckets or incremental gain approximation. The 12 starts match Stage 311. Each start costs one initial evaluation and 96 proposals in three passes of eight rounds.

Walk takes the first best sampled swap even on a loss. Lock freezes both moved channels until the pass ends. Rollback starts the next pass from the earliest best state of this pass, including its starting point. Both combines those rules. Hill accepts only nondecreasing moves and uses neither rule. All five methods keep the earliest global incumbent for reporting. The selected flag identifies the round winner before acceptance and rollback. After records the resulting state.

Policy | Mean best skips | Maximum | Passes restored out of 36
--- | --- | --- | ---
walk | 3514.83 | 3518 | 0
lock | 3514.17 | 3517 | 0
rollback | 3514.17 | 3518 | 29
both | 3514.83 | 3518 | 30
hill | 3514.67 | 3519 | 0

Calibration uses 6144 positions from head 116. Restoring a prefix often changes the state but has little effect on final mean calibration scores. The last restoration cannot affect further proposals.

```bash
source ../stage34/env.sh
python passes316.py
```
