# Stage 230 — Separate history shifts from table writes

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python admission.py "$s"; done`
and `python report.py`. Use Stage 229's rollout harness. All modes
advance the query history on each emitted ID. Live writes every
transition. Frozen blocks every post-prompt write. Base only writes
when the neural model chooses the ID, including on misses. Frozen cap
limits consecutive uses to two. Frozen global and frozen local also
require the Stage 229 confidence counter trained during prefill.

| Admission | Position matches | Prefix total | Uses | Changes | Mean distinct | Mean repeated 4-grams |
|---|---:|---:|---:|---:|---:|---:|
|Live|4793|1484|28178|12167|6.26|20.50|
|Frozen|4532|1282|17869|11329|9.34|14.66|
|Base only|4365|1282|28271|13433|7.21|19.04|
|Frozen cap|5012|1179|6129|2205|5.00|19.30|
|Frozen global|5252|1435|10347|5384|5.99|19.12|
|Frozen local|5222|1102|3588|222|3.64|21.47|

Live reproduces Stage 224 tiers. Freezing the table reduces repeated
four-grams but costs 261 position matches relative to live. Relative
to Stage 229's counter-only freeze, also freezing successors costs
156 global and 284 local matches. Base-only admission can still repeat
a path already present in the table.
