# Stage 151 — Intervene on synthesis passes

Run `python ablate.py` in the Stage 150 environment. Use four disjoint
eight-row blocks of Stage 137 weights with Stage 139 lut grouping.
Width counts explicit coarse wreduce calls, extract controls the explicit
alumacc pass. Other tool-internal transformations remain enabled.

| First row | Modules once | Modules twice | Inline once |
|---:|---:|---:|---:|
|0|906 / 325 / 606|817 / 192 / 534|819 / 192 / 534|
|8|897 / 324 / 598|809 / 190 / 526|816 / 190 / 526|
|16|910 / 326 / 604|829 / 191 / 532|822 / 191 / 532|
|24|918 / 326 / 614|841 / 193 / 543|840 / 193 / 543|

Entries are LUT4 / carry / FF with extraction. A second width pass
closes the carry and register gap on every block. LUT counts still vary.
With both passes omitted the two source forms produce identical counts.
This isolates a practical intervention in this Yosys version without
proving equivalence of the netlists or a specific worklist mechanism.
