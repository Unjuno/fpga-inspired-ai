# Stage 462 — Schedule by fanout or routed wire count

Run `python weighted462.py` then `python report.py` after Stage 461. Keep the routed code and gating fixed. Only the source word order changes, with no hardware selector. Use the Stage 458 dynamic program and byte lookup tables to sum weighted changes for 240 monitored bits. Fit on 64 Stage 352 block 4 positions with equal weights, sink counts or wire counts from placement 1. Independently replay active subsequences per lane, checking the calibration objective, arithmetic and unweighted Stage 458 totals. Evaluate the Stage 460 long traces on all three placements.

| Policy | Changes | Sink-weighted | Wire-weighted placement 1 | Placement 2 | Placement 3 |
|---|---:|---:|---:|---:|---:|
| Prior or equal |235968365|1083535035|3849721720|3812397688|3848979538|
| Sinks |236629144|1077725052|3837339105|3798286385|3835766359|
| Wires |236195178|1079066131|3837880600|3800012343|3836539349|

Equal weighting reproduces the prior totals. Fanout weighting adds 660,779 raw changes but lowers the sink-weighted count by 0.54%. It also beats placement 1 wire weighting on all three routed evaluations. Repeated placement rows share the same trace. These weighted counts cannot establish energy savings.
