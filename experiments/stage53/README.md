# Stage 53 — combine width reduction with signed-digit quantization

Run `source ../stage34/env.sh && python combine.py && python summarize.py`
using the Stage 49 environment. Apply Stage 52 repair before quantizing
all FFN matrices with Stage 38 per-output scales. Six widths × eight
codebooks × three domains. Width 192 leaves the original network intact
before quantization. Compare with the unquantized dense teacher.

Selected points from the observed lower envelope of worst-domain KL versus
modeled scalar additions per token. Limit 0 allows all signed digits.

| Width | Bits | Limit | FFN adds | Max KL | Max top-one disagreement |
|---:|---:|---:|---:|---:|---:|
|32|8|1|26909|.035540|13.87%|
|32|4|0|29486|.003001|2.83%|
|64|4|0|58748|.000533|1.56%|
|96|4|0|87363|.000232|0.69%|
|96|5|0|117366|.000103|0.35%|
|192|8|0|406539|.000000305|0.10%|

Width 32 with a single power of two per nonzero weight gives the fewest
adds but much higher KL than conventional 4-bit rounding. No two-term
8-bit option lies on this particular envelope. Selection is descriptive
on reused domains. Counts omit scale, activation, attention and routing
costs, assume free shifts and sign, and exclude sharing. Inference uses
dequantized FP32. These ratios do not measure throughput or FPGA area.
