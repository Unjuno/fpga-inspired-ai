# Stage 536 — Price a sticky timeout in the read arbiter

Run `python watch536.py` with Stage 525 tools. Route head 116 at depth 16 on HX8K CT256, placements 7–12. Test powers of two so the terminal test is a reduction AND. Include the Stage 535 lowest mean setting of 16. The counter stops and the balance register freezes after release.

| Threshold | Cells | Registers | Median MHz |
|---|---:|---:|---:|
|Fixed three from Stage 528|861|425|107.51|
|8|875|429|110.42|
|16|876|430|106.29|
|32|877|431|108.01|
|64|879|432|109.09|

The logic cost grows by 14–18 cells. Six placements give limited evidence for frequency differences. Stage 540 removes this source of variation.
