# Stage 43 — synthesize Transformer constant multipliers

Use Stage 38 Python packages and install
`python -m pip install yowasp-yosys==0.72.0.0.post1310`.
Ensure yowasp-yosys is on PATH. Run
`source ../stage34/env.sh && python synth.py` from here.
Recorded Yosys 0.72 fef57373c. Temporary Verilog and JSON are regenerated.

Take the first three input columns and first 16 outputs from each of four
block-zero projection matrices in Stage 38, unrestricted 8-bit codes. Each
combinational circuit maps one unsigned byte to 16 signed 16-bit products.
Compare multiplication by positive magnitude, expanded binary shifts and
non-adjacent signed-digit shifts. All apply final sign separately. Map with
Yosys synth -noabc then ABC -lut 4. Evaluate each mapped netlist for all
256 inputs against exact integer products (147456 scalar comparisons).

| RTL | Sum of generic 4-LUTs across 12 separately synthesized banks |
|---|---:|
| Multiply |4636|
| Binary |3757|
| Signed digit |3249|

Signed digits used fewer LUTs than binary on 12/12 banks, 13.5% fewer
in aggregate. The effect ranges from 6 to 94 LUTs per bank. Results depend
on synthesis passes and these particular constants. No DSP blocks, dedicated
carry chains, place-and-route, timing, scales or downstream accumulation.
Unsigned inputs are an arithmetic harness, not the full Transformer datapath.
