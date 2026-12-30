# Stage 231 — Place global and local confidence in the FIFO tiers

Use Stage 221 tools with `source ../stage34/env.sh`, then
`for m in global local frozen_global frozen_local; do python check_conf.py "$m"; done`
and `python report_conf.py`. Specialize confidence.v for each policy.
Initialize confidence at one, update only on the first 63 observed
targets, then accept at two or above. Global and local continue learning
successors. Frozen variants block writes after prefill. Update the
FIFO victim pointer on actual insertion. Store local confidence beside
each successor, updating only the longest matching tier. The short
tier still records its successor when a longer key matches.

Replay all 117,230 teacher-forced positions against Stage 229 and
230 software. Every decision and accepted ID matched. Counts below
cover the last 32 targets per window. The hit figures count correct
accepted IDs, including agreements with the base model.

| Policy | LC | RAM | Median MHz | Stage 124 correct / accepted | Stage 112 correct / accepted |
|---|---:|---:|---:|---:|---:|
|Global|899|5|106.42|1593 / 2173|3915 / 5418|
|Local|869|5|102.97|783 / 908|1810 / 2132|
|Frozen global|893|5|104.47|1014 / 2010|2446 / 4876|
|Frozen local|883|5|104.32|519 / 1385|1259 / 3164|

Local state fits unused row bits with the same five blocks as Stage
221. The standalone four-clock controller uses a 128-clock clear on
the first request. Timing uses three unconstrained HX8K routes, without
base computation, pin constraints or physical measurements.
