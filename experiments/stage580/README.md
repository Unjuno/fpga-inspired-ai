# Stage 580 — Measure parent traversal and full-row reconstruction

Run `python rows580.py` then `python ../stage583/report583.py 580`. Rotate three paths by batch and pass, warming each first. Include input ID lookup, five-weight gate calculation and dense count output. Exclude the neural expert, construction and validation. One CPU thread. Median of three paired flattened time / candidate time ratios follows. A ratio above one favors the shared representation.

| Domain | Batch | Exact | Scaled |
|---|---:|---:|---:|
|329|32|0.395|1.067|
|329|256|0.269|1.003|
|364|32|0.411|1.088|
|364|256|0.274|1.040|

Exact parent replay is slower because it repeatedly scales the full vector. Distributing the factors brings the smaller representation close to the flattened baseline. No gate weights changed. Short shared-host timings are exploratory.
