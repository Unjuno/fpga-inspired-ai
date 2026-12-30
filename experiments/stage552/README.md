# Stage 552 — Price phase changes at routed clocks

Run `python routed552.py`. Use Stage 551 pairs with fresh seeds 171–186, six placements per policy from Stages 528, 530, 536 and 547. Only include designs with routed clocks. Each mean covers 768 simulated batches with individual service deadlines sampled at that placement's frequency.

| Policy | Estimated mean µs | Wins / losses vs once |
|---|---:|---:|
|Once|11.3142|—|
|Wide 16|13.1094|0 / 768|
|Wide 64|12.8893|0 / 768|
|Tight 16|12.0029|56 / 712|
|Tight 64|11.9379|117 / 651|
|Fixed three|12.0495|125 / 643|
|Bypass|11.1702|485 / 283|

Bypass saves about 1.27% on the overall mean versus once. Once leads bypass on TB, 11.727 versus 11.836 µs. None of the reversible designs improves the pooled estimate. Reused internal timing estimates exclude physical memory, external interface and board delays.
