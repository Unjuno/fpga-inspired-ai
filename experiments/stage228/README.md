# Stage 228 — Where the rollout comparison reverses

Run `python strata.py` after Stages 224 and 226. Pair each rollout
with the base using the same seed, source and window. Split the
24 first windows used by Stage 223 from the other 295. Each split
contains README and Python sources. Entries below are changes in
position matches, summed across the three seeds. Positive favors
the policy. The CSV includes every mode and counts better and worse
rollouts, excluding ties from those two columns.

| Mode | First README | First code | Later README | Later code | Total |
|---|---:|---:|---:|---:|---:|
|Tiers|−6|−34|61|−1060|−1039|
|Cap 1|−1|47|39|−438|−353|
|Cap 2|0|15|19|−335|−301|
|Gram 4|3|−20|63|−739|−693|
|Both 4|−23|−18|−60|−1933|−2034|

Cap 2's entire original 15-match advantage came from first code
windows. Later code windows more than reverse it. Later README
windows show a small positive total. The groups differ in size and
content. This split localizes the observed changes without attributing
them causally to file type. Repeated seeds are not independent prompts.
