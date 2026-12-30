# Stage 467 — Retrospective selection of register replication

Run `python select467.py` after Stages 464 and 466. For each head use the three paired frequency differences from placement seeds 1–3. Apply the selected variant to every seed 4–6. Compare mean paired changes against always keeping the original circuit, counting unchanged heads as zero.

| Rule | Replicated heads | Mean MHz change | Mean extra cells | Mean extra routing records |
|---|---|---:|---:|---:|
| Always |116, 117, 118|−0.789|10.67|36.00|
| Positive median difference |116|+1.147|4.00|26.11|
| Every difference positive |None|0|0|0|

The median rule keeps the head with gains in all three later placements. One tied pilot pair prevents its selection under the strict rule. This analysis was proposed after inspecting Stage 466. Although the decision function reads only the first three pairs, its apparent advantage needs prospective testing. Timing is estimated and additional cells and wires are real tradeoffs in these routes.
