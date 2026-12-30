# Stage 449 — Route a registered activation selector

Run `python feed449.py` after Stage 447 with Stage 446 tools. Run `python report.py` to summarize Stages 445–449. Replay head 116 on 64 Stage 364 block 0 positions, 24,576 beats per variant. All sums and valid cycles passed. Supply a 32-bit group for 16 beats, external group/term index and preordered weights. A registered feeder selects one byte using the term or a hardwired 96-entry two-bit table. This adds one cycle. Weight storage, index generation and runtime reconfiguration are excluded.

| Order | Isolation | Logic cells | Median MHz |
|---|---|---:|---:|
| Original | Off |693|106.849|
| Original | Either |808|98.892|
| Joint | Off |721|106.849|
| Joint | Either |835|100.990|

Same routing assumptions as Stage 446. Joint ordering alone costs 28 cells. Combining both changes costs 142 extra cells and lowers median estimated frequency. Stage 448 transition counts exclude the feeder, so whole-design energy savings remain unknown.
