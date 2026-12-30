# Stage 477 — Fold four dot products onto fewer multipliers

Use the Stage 473 environment and source `../stage34/env.sh` from each stage. Run `python fold477.py`. Keep the Stage 473 ahead encoder and mask, add input ready, and hold the encoded word for S = 4/P cycles with P parallel split multipliers. Reuse each adder across S rotating partial sums. Each complete rotation restores canonical lane order. The downstream sink must accept each valid result. No output stalls are modeled.

Check ready timing, every accepted bus word, every result cycle and every signed sum using eight native Stage 364 block 1 positions per head. Repeat with two extra idle cycles after each seventh word. The source holds offered data until accepted. Route each design on HX8K CT256 with automatic pins and seeds 4–6. Exclude the asynchronous reset-to-ready path when identifying the internal clock path. The first timing parser assumed just one same-domain path and failed when nextpnr included asynchronous paths.

| P | Median cells | Median MHz | Estimated million input words/s | Saturated cycles for 3072 words |
|---|---:|---:|---:|---:|
|4|823|154.34|154.34|3077|
|2|512|155.28|77.64|6149|
|1|364|155.96|38.99|12293|

Throughput divides internal frequency by S. Four words produce four signed sums. The final input beat to result takes 4+S edges. The P=4 control uses the same generic shell, which costs more than Stage 473's specialized 763-cell median. These designs retain all four accumulator states and the original 60-bit output. No external queue or memory is included.
