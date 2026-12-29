# Stage 137 — Scale the shared bit-plane serializer

Run `python fanout.py` here with Icarus Verilog 12, NumPy,
yowasp-yosys and yowasp-nextpnr-ice40. Rebuild weights.json using
`source ../stage34/env.sh && python freeze.py` with Stage 56 dependencies.
Use the first 16 coefficients of the first 32 rows of block-zero pack,
checking rows 0 and 1 against Stage 56.

Stage 136's four-input pipelined cores share one input serializer.
Add a result shift register for all designs to fit package pins.
Load a 16-byte vector every eight clocks. Sample the first group of
16-bit outputs 11 clocks after load, then consecutive groups in row
order. Ignore startup outputs. Compare all 277 back-to-back test vectors
against integer dot products before routing. Three seeds, HX8K CT256,
unconstrained pins, 50 MHz target. No external timing or board run.

| Rows | Output lanes | LC | LC per row | Median MHz | Million dots/s |
|---:|---:|---:|---:|---:|---:|
|1|1|264|264.0|171.3|21.4|
|2|1|385|192.5|158.0|39.5|
|4|1|628|157.0|165.2|82.6|
|8|1|1113|139.1|158.4|158.4|
|16|2|2051|128.2|153.1|306.2|
|32|4|3923|122.6|138.6|554.2|

Estimated steady-state rate is median MHz × rows / 8. Cell cost per
row falls throughout the sweep. Frequency is nonmonotonic and lowest
at 32. Estimated dots per cell per second peak at 16 among these points.
Adding rows also changes the weight mix, output width and placement.
The experiment cannot isolate fanout as the sole cause.
