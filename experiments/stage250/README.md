# 250 — Bit-parallel prompt matching

Build one bit mask per prompt token ID, excluding the final position
as a match endpoint because it lacks a known successor. Process the
63 included prompt IDs and every generated ID. Each depth shifts the
previous depth's old mask left one and intersects it with the new ID
mask. Select the deepest nonempty level of length at least two. Traverse
matching endpoints oldest first to rebuild Stage 235's two successors,
then apply Stage 239 minimum. Masks are fixed during generation.
This is a software model. Endpoint reduction has no assigned cycle cost.

|Max depth|Earlier matches|Newer matches|Total prefix|Changes|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|2|5908|5334|2907|9820|19.32|
|3|5837|5232|3035|14430|17.63|
|4|5652|5139|3005|16986|16.32|
|6|5567|4887|2998|18488|15.66|
|8|5323|4720|2892|20065|14.80|
|16|4939|4467|2760|22641|13.25|
|32|4816|4421|2751|23387|12.78|

Stage 244 inputs and denominators. Depth three reproduces Stage 245
full per window and gives the longest total exact prefix. Depth two
wins position matches on both snapshots. Increasing depth steadily
reduces repetition while losing position matches. A literal substring
reference checks 6,720 queries including unary and copied sequences.

```sh
source ../stage34/env.sh
python check.py
for s in 116 117 118; do python shift_match.py "$s"; done
python shift_match.py
```
