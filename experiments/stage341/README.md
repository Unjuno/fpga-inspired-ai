# Stage 341 — CPU rollout timing

Batch one on Intel Xeon Platinum 8573C, PyTorch 2.16.0+cpu, one Torch thread. Use head 116, every eighth Stage 329 window (16 prompts), three orders rotating the three paths and one warmup per path. Each timing includes 64-token prefill and 31 following decode steps, input feedback and Python instrumentation. Model and cache allocation are outside the timer. All arms score the full integer vocabulary and extract top 33. Verify additionally runs the Stage 283 certificate audit. Cached and full paths agree on every predicted ID in this sample.

Median milliseconds per 32 predictions

Mode | Full prefix | KV | KV plus verification
--- | --- | --- | ---
Reference | 52.718 | 26.247 | 41.117
Greedy | 52.206 | 25.613 | 41.409
Full3 | 54.455 | 27.173 | 42.112

Median paired KV/full ratios are 0.501, 0.486 and 0.493. These CPU costs are specific to the machine and shared environment. Compare paths within each stage, as later benchmarks change the score kernel. The common report prints median rollout and head times, median paired ratio to control and first-repetition skips. Run the report after Stages 342, 344 and 345.

```bash
source ../stage34/env.sh
python bench341.py
python report.py
```
