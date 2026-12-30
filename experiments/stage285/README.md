# 285 — Four-way signature selection in RTL

Store the four most recent tags in age order, one row per feature.
Stream 96 entries and drain one clock for either a query or insertion.
Insertion shifts older tags up one slot. Queries accumulate four
distances in parallel and return the minimum distance and age, favoring
the newest tag at ties. Start each window with an insertion and first
asserted. Stream the pre-quantization sign flag separately for the
one-bit design so small negatives rounded to zero keep their sign.
Byte distance uses sign-bit inversion for unsigned ordering.

Icarus checked distance, age and completion against Stage 284's tag
selector. Replay every 64th reference window and a synthetic window
with identical tags, zeros and signed extremes. Query after the first
position and insert at positions 0–3 and positive multiples of five.
This fixed schedule exercises replacement independently of certificates.
Each design processes 1,140 queries and 276 insertions.

|Tag|Cells|RAM blocks|Median MHz|
|---|---:|---:|---:|
|96 signs|247|1|121.54|
|96 signed bytes|476|2|97.48|

Three unconstrained HX8K CT256 routes per variant. Standalone timing
excludes anchor tables, the scoring engine and board measurements.

```sh
source ../stage34/env.sh  # Stage 200 tools
for m in sign byte; do python verify.py "$m"; done
python verify.py
```
