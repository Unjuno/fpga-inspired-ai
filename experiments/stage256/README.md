# 256 — Replay only when the selected endpoint set changes

Aggregate all length-two matches in pass one. Intersect the length
flags over those endpoints, including the last RAM position. If any
repeated length is absent from that intersection, replay using the
deepest qualifying length. Otherwise every retained endpoint would
be identical and the first result is final. Check the replay signal
against direct bit-mask inequality, plus Stage 253's IDs and counts.

|Depth|Replays / 20576|Mean clocks|Cells|Median MHz|
|---|---:|---:|---:|---:|
|2|0|64.00|231|99.97|
|3|2656|72.13|260|83.66|
|6|2666|72.16|399|80.14|

Same three-route setup as Stage 255, one RAM block per layout. At
depth six the added control saves 1,209 replays but costs 19 cells.
Dividing mean cycles by the median frequency gives 0.90 microseconds
per lookup versus 0.81 for Stage 255 and 0.68 for Stage 253. This
estimate excludes loading and downstream scoring. No hardware timing
measurement was made.

```sh
source ../stage34/env.sh  # Stage 200 tools
for d in 2 3 6; do python conditional.py "$d"; done
python conditional.py
```
