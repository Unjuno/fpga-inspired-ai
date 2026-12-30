# Stage 581 — Fuse local increments into winning-token selection

Run `python top581.py` then `python ../stage583/report583.py 581`. Stage 576 margin guard, seed 201, batch 256. Rotate four paths over four passes from token IDs through winning IDs. Flat is Stage 576. Exact and scaled reconstruct in one scratch row per call, then mix. Fused initializes this row with the scaled prior and neural scores and adds weighted local increments before taking the first maximum. All retain the dense neural softmax for unresolved rows.

| Policy | Archive | Flat / exact | Flat / scaled | Flat / fused |
|---|---|---:|---:|---:|
|Five weights|329|0.848|1.044|1.067|
|Five weights|364|0.802|1.001|1.015|
|8/16|329|0.861|0.993|1.044|
|8/16|364|0.849|1.014|1.033|
|14/16|329|0.816|1.000|1.056|
|14/16|364|0.802|0.985|1.029|

Median paired ratios. All skipped counts and winning IDs agree on both archives. The fused path shows small timing gains here. Agreement on ordinary inputs does not ensure equal rounding near a decision boundary.
