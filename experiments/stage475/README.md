# Stage 475 — Retest early enables and delay operand isolation

Run `python holdout475.py` after Stage 473. Use placement seeds 7–9 for the same three heads. Compare the Stage 472 registered decode, the ahead variant, and a late variant that captures all valid operands but uses the same early mask to gate partial products and subsequent work. This lets identical activation registers merge. Replay native sums with gaps and verify valid timing as in Stage 473.

| Mode | Median cells | Median registered cells | Median MHz | Faster pairs vs decoded |
|---|---:|---:|---:|---:|
| Decoded |791|387|140.390|baseline|
| Ahead |763|356|152.952|9/9|
| Late |728|332|148.655|8/9|

Ahead has median paired frequency ratio 1.08027 and first-result time ratio 0.82284. Late gives 1.05013 and 0.84646 respectively. Compute time from first beat capture through the fourth beat and pipeline drain at each estimated frequency, eight intervals for ahead and late versus nine for decoded. At a common clock the saving is one interval. The stream accepts a beat per cycle. These estimates omit board constraints and stalls. The extra mask travels internally alongside the bus. No timing claim for a separate external link.
