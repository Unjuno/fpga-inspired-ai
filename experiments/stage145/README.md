# Stage 145 — Route the joint partitions

Run `python compare.py` with Stage 137 tools after Stage 144. The mode
labels identify the initial grouping. Stage 143 emits the final plan.
Check 277 input vectors and route three HX8K seeds per design.

| Rows | Lut start LC / median MHz | Share start LC / median MHz |
|---|---:|---:|
|4|538 / 147.3|536 / 153.8|
|8|921 / 145.5|916 / 145.5|

The eight-row share start uses five fewer cells despite its higher
estimated table cost (69 vs 65). It saves seven cells versus Stage 143's
independent lut control. This small improvement is specific to these
weights and implementation. All frequencies are post-route estimates.
