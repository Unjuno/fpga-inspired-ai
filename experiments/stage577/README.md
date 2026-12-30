# Stage 577 — Rotate expanded, streamed and margin-based top-one inference

Run `python time577.py` and `python ../stage578/report578.py`. Match Stage 575 inputs and batch size. Expanded restores every count row and mixes as in selective Stage 575 before argmax. Streamed skips w=16 and reduces remaining scores without count or mixture expansion. Guard adds the Stage 576 margin test. Warm each path then rotate first execution by batch and pass over three passes. Include ID lookup through winning ID production. Median summed milliseconds and median of paired time ratios follow.

| Archive | Policy | Expanded | Streamed | Guard | Expanded / guard | Streamed / guard |
|---|---|---:|---:|---:|---:|---:|
|329|Five weights|280.05|177.82|148.91|1.838×|1.194×|
|364|Five weights|808.49|525.00|449.31|1.790×|1.168×|
|329|8/16|171.79|95.83|97.23|1.832×|1.016×|
|364|8/16|487.36|264.24|269.91|1.729×|0.979×|
|329|14/16|259.15|167.08|133.55|1.940×|1.250×|
|364|14/16|756.51|497.05|402.88|1.878×|1.210×|

No changed IDs. The streamed comparison isolates the extra margin check. At 8/16 it skips no additional work and relative timing varies around parity. Ratios of medians may differ from median paired ratios. These are CPU measurements on a shared host with one seed.
