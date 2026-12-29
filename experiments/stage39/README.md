# Stage 39 — sharing multiple constant multipliers

Run `source ../stage34/env.sh && python share.py` here using the Stage 38
environment and model. Within each input column and contiguous output tile,
compute one product per distinct nonzero magnitude, then route with sign.
Normalization additionally factors out powers of two for free post-shifts.
No sharing across layers. Tile 384 covers each matrix. For every layer
and policy check reconstruction against integer matvec on one seeded vector.
The arithmetic identity follows directly from restoring the removed factor.

| Tile | Exact magnitude adds | Odd factor adds | Max odd product fanout |
|---:|---:|---:|---:|
|1|611242|611242|1|
|4|605152|595693|4|
|16|582530|545249|7|
|64|517601|445562|14|
|384|405637|347694|43|

Unrestricted 8-bit signed digits above. With the Stage 38 two-term restriction,
odd factor sharing across all outputs reduces 465364 to 258295 adds but raises
maximum fanout from 1 to 119. The limit changes quantized weights. Sharing
itself preserves the corresponding integer map. No new NLL measurement.

Each unique product costs digit count minus one. Row accumulation costs
nonzeros minus one for nonempty rows. Fanout counts consumers of products
requiring arithmetic, excluding direct shifts. These are structural counts.
Routing congestion, buffer duplication, width, frequency and energy unmeasured.
Raw CSV includes both codebooks, both sharing rules and all 12 matrices.
