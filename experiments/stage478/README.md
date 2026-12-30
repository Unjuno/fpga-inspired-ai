# Stage 478 — Stationary accumulator banks versus rotating sums

Run `python banks478.py` with Stage 477 tools. Replace rotation by a write index advanced only on valid partial products, including disabled zero terms. Mux reads the selected register into a shared addition expression. Local expresses independent additions with per-register enables. Both keep P split multipliers. Repeat the same readiness, timing, arithmetic and gap checks and three placements per head.

| P | Accumulator | Median cells | Median MHz | Estimated million words/s |
|---|---|---:|---:|---:|
|2|Rotate|512|155.28|77.64|
|2|Mux|549|148.50|74.25|
|2|Local|522|154.34|77.17|
|1|Rotate|364|155.96|38.99|
|1|Mux|436|105.43|26.36|
|1|Local|405|158.38|39.59|

The indexed shared expression uses more cells and has lower median frequency than the local version at both widths. Local costs 41 cells over rotation for P=1. Stage 479 checks whether that extra area reduces state changes.
