# Stage 470 — Register signed multiplier partial products

Run `python pipeline470.py` and Stage 471 verification. Using the Stage 469 setup and placements, replace each signed 8×6 multiplier with two smaller products. Split weight b at bit K. The low K bits are zero extended and the high 6−K bits are signed. Register products independently and add the shifted high product to the low product one cycle later. Delay gating, first, last and valid controls together. Throughput remains four dot sums per four valid beats. The final beat to output delay grows from four to five edges.

| K | Median cells | Median MHz | Paired median MHz gain | Faster pairs | Paired median routing record change |
|---|---:|---:|---:|---:|---:|
|2|767|123.092|13.755|8/9|−445|
|3|767|125.913|21.351|9/9|−306|
|4|767|124.813|15.334|8/9|−466|

Baseline medians are 825 cells and 106.135 MHz. Each split uses 95 more registered cells, yet fewer total packed logic cells in every pair. K=3 gives the highest median frequency of these options. In 26 of 27 routes the reported launch now belongs to the coded bus. These HX8K estimates exclude board constraints and memory delivery.
