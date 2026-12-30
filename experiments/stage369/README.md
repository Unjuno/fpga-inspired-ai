# Stage 369 — Switching width under changing arrivals

Use the Stage 365 wall-clock dispatcher with 65 requests per run and eight rotated repetitions on disjoint Stage 352 window blocks. Replay 16 gaps each of sparse (4.5 ms), regular (1.4 ms), clustered (15 gaps of 0.1 ms then 20 ms) and rush (zero) traffic. Reverse reverses the order of these four phases. Use native greedy feedback and head 116. Check IDs against direct single-stream replay. No differences were observed.

Compare fixed4 and ready8 with cap4 (ready4) and pad4. Pad4 uses width four with 4–11 waiting requests, otherwise ready8, and pads a final three-request group to four. Policy selection uses only current backlog and end of input.

Median across runs of median / nearest-rank p95 latency in ms

Order | Fixed4 | Ready8 | Cap4 | Pad4
--- | --- | --- | --- | ---
Forward | 11.40 / 20.88 | 13.22 / 22.37 | 7.21 / 21.38 | 10.46 / 22.08
Reverse | 15.51 / 33.96 | 15.11 / 35.64 | 11.93 / 32.62 | 15.81 / 36.25

Cap4 has the lowest median in both orders. The extra switching rule does not win either tail comparison. Fixed4 has the lowest forward p95. These CPU observations include scheduler noise and finite workload effects. See Stage 365 for timing boundaries.

```bash
source ../stage34/env.sh
python mixed369.py
python report.py
```
