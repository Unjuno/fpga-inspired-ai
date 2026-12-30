# Stage 233 — Separate accepted accuracy from net improvement

Run `source ../stage34/env.sh && python observed.py && python report_observed.py`.
Use the same decision schedule as Stage 231, evaluating only targets
64 through 95 (one-based) in each window. Every input contains the
actual previous target, including after prefill. Live is the Stage 221
cache without confidence gating. Compare against the Stage 189
weight-four base on precisely those positions. Count gains where
the cache repairs a wrong base prediction and losses where it replaces
a correct one. Pool three seeds per dataset.

| Dataset | Policy | Accepted accuracy | Gained | Lost | Final accuracy | Estimated cycle saving |
|---|---|---:|---:|---:|---:|---:|
|124|Live|66.27%|2210|411|35.93%|36.48%|
|124|Global|73.31%|1195|198|33.31%|21.17%|
|124|Local|86.23%|236|155|30.32%|8.78%|
|124|Frozen global|50.45%|1052|1653|28.09%|19.57%|
|124|Frozen local|37.47%|286|2261|23.60%|13.45%|
|112|Live|63.81%|6434|1156|34.30%|35.05%|
|112|Global|72.26%|3186|460|31.40%|18.38%|
|112|Local|84.90%|753|329|28.78%|7.16%|
|112|Frozen global|50.16%|2787|3890|27.04%|16.53%|
|112|Frozen local|39.79%|859|4749|23.87%|10.69%|

Base accuracy is 30.05% on Stage 124 and 28.29% on Stage 112.
Local confidence gives the highest conditional accuracy but repairs
few base mistakes. Live yields the largest aggregate gain and most
skips. Freezing the successor table hurts both datasets. The cycle
model charges four clocks per probe plus 3,336 on a miss versus 3,336
for bypass. It excludes prefill, features and I/O. Stage 231 routes the
controller alone. These teacher-forced gains do not carry over to
the self-fed continuations of Stages 229 and 230.
