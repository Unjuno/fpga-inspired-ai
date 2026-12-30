# Stage 360 — Buffer depth and pipeline drain

Keep one producer and one consumer. A ring of depth D lets fill i start only after decode i−D completes. FIFO queues order both stages. Depth one forces serialization. Each four-stream slot uses 442,368 KV bytes plus separate outputs and scratch. Jobs are submitted up front, so only KV slots are bounded. Replay Stage 359 greedy inputs at three backlog lengths with eight rotated repetitions.

Median paired speedup over one slot

Groups | Two slots | Three slots | Four slots
--- | --- | --- | ---
2 | 1.214 | 1.289 | 1.238
8 | 1.413 | 1.437 | 1.487
32 | 1.682 | 1.598 | 1.656

At 32 groups two slots achieve 29,261 predictions/s from median wall time, with 7.91 ms to first completion versus 7.29 ms for one slot. Extra slots give no consistent gain. With just two groups a depth above two cannot alter dependencies. Differences there illustrate timing noise.

```bash
source ../stage34/env.sh
python ring360.py
python ../stage359/report.py 360
```
