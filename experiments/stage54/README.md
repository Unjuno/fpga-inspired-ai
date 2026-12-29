# Stage 54 — ordering quantization and local repair

Run `source ../stage34/env.sh && python ordering.py` under Stage 53 conditions.
All methods start from its repaired network and quantize all FFN projections.
Standard applies no further fit. Parallel recalibrates down weights after
quantizing all packed projections, using one common activation capture.
Sequential refreshes activations after each down refit and quantization.
Same two calibration batches, original dense targets and .001 ridge.

| Width | Bits | Standard worst KL | Parallel | Sequential |
|---:|---:|---:|---:|---:|
|32|3|.017576|.022923|.020273|
|32|4|.003001|.005960|.005730|
|32|5|.002022|.001584|.001676|
|64|3|.006378|.006179|.006904|
|64|4|.000533|.000477|.000404|
|64|5|.000305|.000283|.000278|
|96|3|.001211|.001418|.001574|
|96|4|.000232|.000239|.000243|
|96|5|.000103|.000110|.000115|

Standard wins five of nine cells on maximum teacher KL across the three
reused domains, including every width-96 cell. Recalibration helps at
width 64, with no universal best order. Raw data also include the modeled
addition counts, which vary as the integer codes change. No timing claim.
