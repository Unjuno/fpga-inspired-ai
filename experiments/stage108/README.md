# Stage 108 — Low-bit screening and FP32 refinement

Run `source ../stage34/env.sh && python shortlist.py` here. Score all 2048
tokens with symmetric per-row max quantization of both normalized hidden
states and weights. FP32 emulates integer dots (96 × 127² fits exactly),
retaining weight scales and dropping the common positive activation scale.
Gather the highest scoring rows and recompute their dots in FP32.
Count unordered top-five set mismatches vs dense FP32 on 40,192 Stage 105
positions (A, 34101). Size 5 preserves the coarse set.

| Bits | 5 | 6 | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
|4|14111|6409|259|0|0|0|
|6|3094|148|0|0|0|0|
|8|648|8|0|0|0|0|

Every observed error excluded a required row before refinement. Zero
observations are sample-specific. The design still stores FP32 weights
and needs indexed reads and selection logic. No speedup is measured.
