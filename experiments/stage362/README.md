# Stage 362 — Native feedback loop

Move all 32 predictions into a single C++ call per group, including feedback and the optional repeated-trigram filter. KV prefill remains in PyTorch. Compare three scheduling policies with Python feedback and the same three with native feedback in one build. Use Stage 352 windows starting at 200, two alternating blocks of 12 groups per stream count and six rotated orders. All IDs match the direct Python path.

Median paired speedups. The first three columns compare Python to native with scheduling fixed. The last two compare native direct to each native parallel schedule.

Streams | Mode | Direct | Pingpong | Dual | Native pingpong vs direct | Native dual vs direct
--- | --- | --- | --- | --- | --- | ---
1 | Reference | 1.102 | 1.482 | 1.025 | 1.423 | 1.090
1 | Greedy | 1.089 | 1.486 | 1.137 | 1.453 | 1.222
1 | Full3 | 1.157 | 1.990 | 1.252 | 1.517 | 1.132
4 | Reference | 1.022 | 1.150 | 1.070 | 1.262 | 1.168
4 | Greedy | 1.050 | 1.150 | 1.095 | 1.684 | 1.661
4 | Full3 | 1.153 | 1.493 | 1.225 | 1.733 | 1.710

Removing repeated Python dispatch helps most in the single-stream pipeline with trigram blocking. The combined comparison includes history handling, tensor indexing and foreign-call overhead. The common Stage 359 reporter uses Python direct as the denominator for all paths.

```bash
source ../stage34/env.sh
python native362.py
python report.py
python ../stage359/report.py 362
```
