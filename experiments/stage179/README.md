# Stage 179 — Exact screening by the three remaining terms

Run `source ../stage34/env.sh && python prune.py`. For every input sum
the three suffix maxima, respecting that the high ID chunk uses only
eight entries. This is an upper bound on the suffix of every word.
Keep a prefix if its score plus the bound reaches a lower bound on
the winning score. Equality must survive to preserve smallest-ID ties.

Range adds the three minima to the highest prefix. Leader evaluates the
first ID of that prefix. Singletons also evaluates every one-member
prefix. The full suffix matrix is computed offline for checking.
Numbers are mean surviving IDs per Stage 124 position (30,305 per head).

| Seed | Range | Leader | Singletons |
|---|---:|---:|---:|
|116|64.23|5.91|3.62|
|117|81.13|7.19|2.93|
|118|71.77|7.42|3.76|

No winners changed. Every survivor here belongs to a one-member prefix.
Counts omit the cost of constructing the lower bound. Singletons already
scores 794, 683 or 924 words respectively. This is a candidate-count
experiment with no measured acceleration. Stage 181 stresses transfer.
