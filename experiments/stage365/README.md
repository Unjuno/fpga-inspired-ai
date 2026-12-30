# Stage 365 — Wall-clock dynamic batch dispatch

Replay scheduled arrivals against actual Stage 362 native greedy inference on a shared CPU. Two single-worker FIFO executors handle prefill and decode. Two preallocated eight-stream KV banks alternate. Before reusing a bank, the dispatcher waits for its previous result. The Python source retains all outstanding requests. This bounds active KV state, not the upstream backlog. Timestamp completion at decode return before final tensor assembly. Sleep jitter and contention contribute to delays measured from scheduled arrivals.

Use head 116 with five disjoint groups of 67 Stage 364 prompts. Each repetition rotates the five policies. Light and steady arrivals are 4 and 1.5 ms apart. Burst sends 16 requests 0.1 ms apart every 24 ms. Backlog starts all requests together. Fixed policies wait for 4 or 8 and duplicate the final request for padding. Ready dispatches the largest available power of two up to its cap. Wait8 delays until eight are available, the oldest reaches 1 ms or all remaining requests have arrived. Each real request returns 32 predictions. All IDs agree with single-stream direct replay.

Median across five runs of the nearest-rank p95 response time in ms

Load | Fixed4 | Fixed8 | Ready4 | Ready8 | Wait8
--- | --- | --- | --- | --- | ---
Light | 19.51 | 40.98 | 3.31 | 3.39 | 4.51
Steady | 13.55 | 24.15 | 16.39 | 9.10 | 12.49
Burst | 17.56 | 20.99 | 18.59 | 20.61 | 25.61
Backlog | 71.27 | 65.54 | 64.78 | 65.53 | 66.54

Waiting for full groups hurts light traffic. Fixed4 leads on bursts. These finite trials are sensitive to host scheduling. Use Stage 353 prerequisites. The report prints median latency, p95, useful predictions/s over the arrival horizon and requests per launch, each summarized across runs.

```bash
source ../stage34/env.sh
python live365.py
python report.py
```
