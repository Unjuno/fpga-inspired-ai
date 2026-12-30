# Stage 547 — Route a reversible lead counter

Run `python rearm547.py` with Stage 525 tools. Head 116, 16 words, HX8K CT256, placements 7–12. Track the exact word difference even in relaxed mode. Bias the balance by 128 or seven to use unsigned comparisons. Preserve the selected writer's credit while locked. A shared streak counter alternates between detecting absence and recovery.

| Policy | Cells | Registers | Median MHz |
|---|---:|---:|---:|
|Once from Stage 536|876|430|106.29|
|Wide 16|918|436|88.74|
|Wide 64|923|438|90.45|
|Tight 16|883|431|105.04|
|Tight 64|886|433|107.05|

The nine-bit variants cost 42–47 extra cells and lose frequency. A four-bit balance keeps timing closer to the one-way controller but changes the relaxed budget. The wide range assumes at most 128 words per stream.
