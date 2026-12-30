# Stage 567 — Execute selected neural rows on CPU

Run `python skip567.py` after Stages 562–565. Retrain seed 201 and reconstruct count-only gate inputs directly from the four context tokens. Compare full neural evaluation plus mixing against selecting non-skipped rows, running the network, copying the count probabilities and writing mixed results back. All eight runs had zero maximum absolute probability difference and zero changed top-1 IDs versus their own full path. Skips and NLL matched the cached sweep.

| Policy | Skips 329 | Speed ratio 329 | Skips 364 | Speed ratio 364 |
|---|---:|---:|---:|---:|
|Five weights|3109|1.056×|8682|1.318×|
|Override 4/16|10032|3.775×|29465|5.294×|
|Override 8/16|7733|1.992×|23472|2.430×|
|Override 14/16|3735|1.238×|10378|1.035×|

One CPU thread, batches of 256 with a partial tail. FP32 neural layers, FP64 softmax and probability mixing. Warm both paths for each batch and alternate order over four timed repeats. Divide median summed full times by median summed selective times. Raw nanoseconds include row selection and output assembly. Count probabilities and gate weights are precomputed and excluded. Shared-host timing varied substantially even for full evaluation. These ratios do not measure end-to-end speed or FPGA performance. The faster aggressive overrides also lose prediction quality in Stage 565.
