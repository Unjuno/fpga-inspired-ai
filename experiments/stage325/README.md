# Stage 325 — Coarse search duration

Reuse Stage 321 groups, proposal sampler, paired starts and acceptance rule. Spend n rounds on quartets and n on pairs, leaving 24 − 2n rounds for single channels. Each round evaluates four proposals. The eight-round controls reproduce Stage 321 proposal records exactly after renaming. This exploratory follow-up uses the same calibration windows.

Rounds per coarse level | Singleton rounds | Similar mean best | Distant mean best
--- | --- | --- | ---
1 | 22 | 3516.00 | 3516.75
2 | 20 | 3516.75 | 3516.75
4 | 16 | 3516.17 | 3516.17
8 | 8 | 3514.33 | 3515.92

Both two-round variants reach the same mean calibration score. Stage 326 checks how their transfer differs.

```bash
source ../stage34/env.sh
python span325.py
```
