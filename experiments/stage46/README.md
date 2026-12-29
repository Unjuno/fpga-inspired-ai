# Stage 46 — operand isolation in FFN down projections

Run `source ../stage34/env.sh && python isolate.py` using Stage 38 dependencies.
Capture FFN products before each down projection on the first two training
batches of Stage 34 A seed 34101. Group channels in original order, by
ascending calibration RMS, or by one seeded random permutation. For each
layer calibrate a threshold on group maximum absolute activation at the
requested quantile. Skip a group for a token only when below threshold.
Restore channel order before dense evaluation. Zero-fraction controls match
the original test NLL 4.171246 exactly. Raw CSV includes all 60 jobs.

| Target 25% | Native skip / NLL | RMS skip / NLL | Random skip / NLL |
|---|---|---|---|
|1|24.44% / 4.171263|24.44% / 4.171263|24.44% / 4.171263|
|4|22.61% / 4.173353|24.89% / 4.170554|22.60% / 4.173977|
|8|21.37% / 4.175082|25.47% / 4.170332|22.08% / 4.175469|
|16|21.73% / 4.173080|25.63% / 4.170565|22.24% / 4.172926|
|32|22.27% / 4.173959|25.83% / 4.170835|21.04% / 4.175672|

RMS grouping kept realized skip rates closer to target for groups larger
than one. Realized budgets differ. Small NLL changes on a reused test set
do not establish better generalization. Skip denotes potential down-projection
MAC fraction only. All gates and up projections still run. Masking in FP32
does not measure physical switching, power, or sparse kernel performance.
