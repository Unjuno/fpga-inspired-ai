# Stage 226 — Apply repetition constraints to both paths

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python veto.py "$s"; done` and
`python report.py`. Repeat Stage 224 with a shared set of forbidden
IDs. For each suffix of length k−1 collect all its previous successors
within the generated history. Reject a cache suggestion in the set.
If the base winner is forbidden, choose the best permissible integer
score, breaking ties by smaller ID. Changes count deviations from the
unconstrained base winner on the current trajectory.

Both k uses all generated history. Cap3 denotes a trigram veto plus
a two-hit cap. Short3 checks trigrams only in the latest eight IDs.

| Mode | Position matches / 30624 | Prefix total | Mean distinct IDs | Mean repeated 4-grams | Mean longest run |
|---|---:|---:|---:|---:|---:|
|Both 2|3195|648|18.44|0|1.94|
|Both 3|3458|804|15.88|0|2.78|
|Both 4|3798|916|14.80|0|3.37|
|Cap3|3842|688|12.77|0|2.97|
|Short3|3604|804|12.15|9.42|2.48|

Full-history bans eliminate duplicate four-grams by construction.
All reduce agreement with the reference, including the initial prefix.
Even the eight-token filter loses 1,536 position matches relative to
Stage 224 Gram 3. The history span and scope of enforcement both
change in that comparison. Repository code legitimately repeats
token sequences. Low repetition alone is a poor selection criterion.
