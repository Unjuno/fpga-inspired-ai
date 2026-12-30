# Stage 560 — Audit exact context reuse and a count baseline

Run `python count560.py`. Use the Stage 556 split. Start with training unigrams smoothed by adding 0.5 per vocabulary entry. For each available suffix from length one through four, interpolate counts with the shorter distribution. With N observations and D distinct successors, assign probability (count + D × shorter probability) / (N + D). No evaluation labels enter the prediction.

Repeat means the exact four-token context and successor occurred in training. New target means the context occurred with other successors. Unseen means the four-token context is absent. These labels are post-hoc analysis only. The unseen_target column separately counts the fraction whose target ID never appeared as a training target.

| Group | 329 examples | NLL | Top-1 | 364 examples | NLL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
|All|11316|2.309|.579|32660|2.032|.624|
|Repeat|6136|.503|.855|19275|.471|.868|
|New target|1115|7.730|.000|3232|7.408|.001|
|Unseen|4065|3.547|.322|10153|3.286|.359|

The count model wins on aggregate over Stage 556. More than half of both sets repeat a training five-gram. A familiar context with a changed successor is particularly difficult. The count dictionary is an additional resource with no matched storage constraint. Overlapping windows and reused templates limit generalization claims.
