# Stage 561 — Combine interpolated counts and learned tables

Run `python hybrid561.py` and `python report561.py`. Retrain the hard bound and soft flat models from Stage 556, split 0123. Give the count estimate from Stage 560 and the network equal probability weight on every example. Only the reporting groups use the correct successor. The dictionary adds memory and lookup work.

| Predictor | 329 NLL | Top-1 | 364 NLL | Top-1 |
|---|---:|---:|---:|---:|
|Counts|2.3086|.5793|2.0324|.6239|
|Hard bound|2.8479|.3908|2.7084|.4099|
|Counts + hard bound|2.1538|.5771|1.9427|.6183|
|Soft flat|2.6206|.4409|2.4732|.4614|
|Counts + soft flat|2.0979|.5782|1.8862|.6188|

Soft flat plus counts reduces average NLL on both sets. The improvement extends to unseen four-token contexts, where mixed NLL is 3.1280 and 2.9361 versus 3.5470 and 3.2858 for counts. The mixture loses to counts on exact repeats and to the network on familiar contexts with new successors. Counts retain the best aggregate top-1 accuracy. The fixed mixture is a starting point for a gate using only training counts and prediction confidence.
