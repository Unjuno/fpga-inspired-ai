# Stage 229 — Saturating confidence on cache predictions

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python adaptive.py "$s"; done`,
`python report.py` and `python -m unittest -q`. Follow Stage 224's
319 prompts and three seeds. Share the model calculation across
policies with identical histories within a prompt. The first prompt
token is excluded from cache history. On each matching key, update
a two-bit saturating counter by +1 for a correct suggestion or −1
otherwise, even if the suggestion was rejected. Start at 1 and accept
at 2 or 3. Global shares one counter per sequence. Local tracks the
longest matching resident key and discards its state on eviction.

Train on observed prompt transitions. During the 32 generated steps
freeze leaves counters alone, self uses the emitted ID as feedback,
and shadow uses the base argmax even when the cache wins. Shadow
requires base evaluation. No policy sees future reference tokens.
All policies keep updating successors. Changes count predictions
different from the model under the same generated history.

| Scope | Feedback | Position matches | Prefix total | Uses | Changes | Mean repeated 4-grams |
|---|---|---:|---:|---:|---:|---:|
|Global|Freeze|5408|1592|14094|5518|21.49|
|Global|Self|5068|1544|26298|8369|22.69|
|Global|Shadow|5476|1415|22882|2047|23.39|
|Local|Freeze|5506|1314|3468|177|21.99|
|Local|Self|5185|1314|22604|3245|24.83|
|Local|Shadow|5399|1314|20554|907|23.25|

Across 30,624 positions, self feedback increases cache use and
repetition relative to freezing. An accepted suggestion automatically
earns a positive update under self feedback. Global freeze leads in
matching prefix length, but all six trail Stage 224 bypass on position
matches (5,832). These are reference comparisons on repeated prompts,
not independent quality ratings.
