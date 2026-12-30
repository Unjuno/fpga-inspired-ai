# Stage 575 — Return full probabilities from sparse count storage

Run `python time575.py` and after Stage 577 run `python ../stage578/report578.py`. Stage 568 protocol, Stage 570 in-place mixing, seed 201, one CPU thread and batch 256. Include lookup, gate computation, expansion, neural work and output mixing. Exclude setup, compilation and validation. Median of two paired full/selective time ratios over each archive follows.

| Policy | 329 | 364 |
|---|---:|---:|
|Five weights|1.124×|1.035×|
|8/16 override|2.054×|2.192×|

All paired probabilities match within this implementation. Both paths restore all 2048 columns. The override changes the quality tradeoff described in Stage 565. Short shared-host timings do not establish hardware throughput.
