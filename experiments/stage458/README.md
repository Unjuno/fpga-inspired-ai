# Stage 458 — Optimize input, link and MAC changes together

Use the Stage 454 environment. From each stage directory source `../stage34/env.sh`. Here run `python -m unittest -q` and `python combined458.py`. Use Stage 457 splits and equal weights for all monitored bits. Start with original order or Stage 447 joint order. Alternate per-field link fitting and shortest-path scheduling until no strict schedule improvement. Save 24 four-digit permutations per head. Each fixed-map search includes all group boundaries, initial reset and final enable drain. The full alternating search has no global optimality guarantee.

To account for operand isolation, move the first active operand and product change of each group to its first beat in the cost model. Leading disabled beats otherwise hold the previous value. This preserves total changes and keeps pairwise boundary costs exact when each lane has at least one active beat per group. All calibration groups passed that check. Reject empty lanes during fitting. Evaluation uses direct replay without this restriction. Each iteration checks the chosen cost against independent Stage 447 replay. Tests also compare 40 random schedules with held boundaries and check rejection of an empty group.

| Start | Code | Dense | Either-zero gating |
|---|---|---:|---:|
| Original | Binary |15353027|14966833|
| Original | XOR2 |15059788|14675814|
| Original | Full |15026639|14648233|
| Joint | Binary |15353027|14966833|
| Joint | XOR2 |15062610|14669694|
| Joint | Full |15031281|14659589|

Full gated joint starts have a lower summed calibration cost (7,294,921 vs 7,296,298, counting each head once) but higher evaluation cost. The best observed total improves 0.286% over Stage 457's 14,690,250. Equal-cost bit counts ignore physical loads and logic activity outside the monitored registers.
