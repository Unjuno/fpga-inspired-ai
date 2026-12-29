# Stage 68 — local alignment errors under identical inputs

Run `source ../stage34/env.sh && python local.py` in Stage 67's environment.
Capture original FP32 gated products independently at all three layers.
Use Stage 67 weight and activation codes with group lengths 8, 16, 32,
64. Compare aligned sums against float64 sums of scaled integer partial
products before applying the output weight scale. Include the final
conversion of aligned results to FP32. Each CSV row summarizes one
domain, layer, group, guard count and rounding mode.

| Guard bits | Floor | Toward zero | Nearest even |
|---:|---:|---:|---:|
|0|.0023474|.0013302|.00033237|
|2|.00042858|.00024178|.000075576|
|4|.000059361|.000034546|.000014731|
|8|0|0|0|

Maximum RMSE divided by reference RMS over 36 layer/domain/group cells.
At zero guard bits floor has negative mean error in all 36. Nearest even
reduces worst relative RMSE by a factor of 7.06. Eight guard bits yielded
exact values for these samples. This is not a universal exactness bound.
The arithmetic result need not predict end-to-end KL ordering.
