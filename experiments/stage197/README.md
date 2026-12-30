# Stage 197 — Bypass before computing the exception bank

Run `source ../stage34/env.sh && python bypass.py`. Aggregate via
`PYTHONPATH=../stage196 python -c "from report import *; report(Path('.'),['method','gate','percent'])"`.
Use low top-two base margin, low peak logit or a ridge predictor of
exception membership on 96 hidden features. Fit centered ridge with
penalty 10 on training positions and set all gate quantiles on training
inputs. A constant intercept cancels at thresholding. Accept a called
exception only if its corrected score exceeds the base winner.

| Gate | Requested | Observed calls | SVD hits / lost | Direct hits / lost |
|---|---:|---:|---:|---:|
|Margin|10%|9.82%|16 / 238|36 / 78|
|Peak|10%|9.08%|65 / 1020|52 / 249|
|Ridge|10%|8.55%|103 / 1279|73 / 240|
|Ridge|25%|24.70%|203 / 1874|83 / 281|
|Always|100%|100%|225 / 2002|93 / 323|

Pool the same inputs as Stage 196. At 8.55% calls, direct retains
73/93 hits. Margin sacrifices more hits but loses fewer base answers.
All tested policies lose net accuracy. Costs are simulated with full
scores for reference. A ridge gate would add a 96-term dot product,
and neither gate timing nor hardware scheduling was measured.
