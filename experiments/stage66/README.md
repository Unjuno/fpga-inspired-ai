# Stage 66 — calibrate the exponent window

Run `source ../stage34/env.sh && python bias.py` as in Stage 65.
For each layer independently choose a signed integer offset from −12 to
4 minimizing activation reconstruction MSE on the first two training
batches of seed 34101. Prefer smaller absolute offsets on ties, then
the lower signed value. Multiply every Stage 65 scale by 2^offset,
keeping one byte per group plus one constant offset per layer.
Use zero offset as the baseline. Raw tables include all three offsets.

| Bits | Group | Fraction | Worst KL zero | Worst KL fit |
|---:|---:|---:|---:|---:|
|4|8|4|.00039634|.00039633|
|4|8|5|.00039979|.00039525|
|4|8|6|.00073336|.00048543|
|4|32|4|.003122|.003122|
|4|32|5|.003032|.0030387|
|4|32|6|.0031805|.0030349|
|8|8|4|8.4209e-7|8.4227e-7|
|8|8|5|1.2595e-5|8.6888e-7|
|8|8|6|.00054888|1.2163e-6|
|8|32|4|2.1567e-6|2.1652e-6|
|8|32|5|1.2873e-5|2.1032e-6|
|8|32|6|.00054888|2.1716e-6|

At four fraction bits, fit reduced low index clips from 1648071 to 146
of 7234560 requests but barely moved teacher KL. With six fraction bits
it improved all four cells, though 4942374 low and 5598 high index clips
remain. Calibration optimizes local MSE and may worsen distribution fidelity.
Counts pool repeated contexts across settings. This is the same checkpoint
and three evaluation domains as Stage 61, without hardware measurements.
