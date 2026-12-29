# Stage 119 — Trace FP32 shortlist disagreements

Run `source ../stage34/env.sh && python trace.py` here. Rebuild head 116
and inspect every Stage 117 global and depth-two FP32 disagreement.
Offsets are zero-based flattened positions. Each record reports one of
eight shortlisted IDs, both FP32 scores, and a full-vocabulary FP64
recalculation from the same FP32 weights and hidden state.

| Input | Offset | Depth | Dense fifth | Gathered fifth | Shared FP32 score |
|---|---:|---:|---:|---:|---:|
|83 README|512|2|46|44|4.796719074249268|
|109 Python|1082|global|45|1463|3.3142693042755127|

Both positions retained all required candidates. Every shortlisted FP32
score matched across kernels. The fifth and sixth scores tied, and topk
selected different IDs from different input shapes or orders. FP64 breaks
both ties in favor of the dense choice. A consistent smaller-ID rule
would choose 44 and 45 respectively, so it changes the first reference.
