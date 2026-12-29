# Stage 107 — Replay the top-five boundary

Run `source ../stage34/env.sh && python boundary.py` here. Use Stage 106's
gap rule on Stage 105 inputs, rerunning normalized FP32 projection only
on selected rows. Compare sets against the original full batch.

| Threshold | Retried / 40,192 | Missed changes | Replay errors |
|---|---:|---:|---:|
|0|0|1|0|
|1e-7|1|0|0|
|1e-6|2|0|0|
|1e-5|13|0|0|
|1e-4|207|0|0|

One known mismatch motivated this test. A perfect catch here gives little
evidence about generalization. No probability or timing guarantee follows.
