# Stage 311 — Placement walks for mixed precision

Treat the sixteen high-precision and sixteen low-precision assignments as a balanced placement. Each proposal exchanges a random high and low channel, preserving the nominal 96-bit budget. Random samples an independent balanced placement. Use Stage 306 floor2/floor4 cuts and exact FIFO replay on the same 64 calibration windows, three decoding modes, head 116. Score by total certified skips out of 6144 positions.

Twelve paired starts use NumPy seeds 31100 through 31111. Charge the initial evaluation and 96 proposals per run, including repeats. Greedy accepts ties and improvements. Anneal also accepts losses of d skips with probability exp(−d/T), cooling geometrically from 12 to 0.25 over 96 moves. Reheat repeats that schedule three times in 32-move cycles. Each method keeps the first highest score. Random records incumbent updates without using the incumbent to generate proposals.

Method | Mean best | Maximum | Distinct masks across runs
--- | --- | --- | ---
Random | 3507.42 | 3512 | 1164
Greedy | 3515.17 | 3519 | 1137
Anneal | 3514.83 | 3518 | 1156
Reheat | 3513.83 | 3518 | 1154

Greedy leads narrowly on calibration. Stage 312 checks all runs and Stage 313 checks the four finalists against the ordinary cache. Run here with NumPy 2.

```bash
source ../stage34/env.sh
python place311.py
```
