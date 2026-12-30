# Stage 330 — Predicted pressure versus routed resources

Run `python compare330.py` here with SciPy. Join Stages 327–329 by ID. Take median wire count and estimated MHz across three routes. Sum skips and scoring word proxies across 35,424 positions. The proxy charges 2944 per scan, eight per candidate and five per check, excluding selection and transport.

Spearman correlations with pressure are 0.595 for wires, 0.435 for cells, 0.004 for MHz and 0.270 for skips. The sample deliberately covers pressure levels. These descriptive correlations over 20 designs give little evidence for using pressure to predict timing.

The observed frontier maximizes skips and minimizes both cells and wires. Clock frequency is excluded.

ID | Cells | Wires | Skips
--- | --- | --- | ---
23 | 309 | 2734 | 20128
270 | 310 | 2694 | 20191
505 | 314 | 2821 | 20197

Both predicted representatives survive. The predictor misses ID 23. Even the two pressure-40 designs differ by 129 wires. ID 505 uses one fewer cell and 42 fewer wires than ID 329 while skipping 36 more scans. This frontier describes the measured subset only.
