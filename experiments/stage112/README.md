# Stage 112 — Transfer a fixed bank layout

Run `source ../stage34/env.sh && python bank_transfer.py` here.
The Stage 111 L=6 choice and calibration inputs remain fixed. Use the
same 6-bit scores, 16 banks, eight-row FP32 refinement and A/34101.
Rebuild tokens.npz with `python snapshot.py` from a checkout containing
8e87577. It tokenizes Stage 80–111 Python and README files separately
in 96-token windows. Uniform IDs are a separate stress test (seed 112).

| Input | Positions | Stripe depth 1 / 2 / 3 errors | Graph 1 / 2 / 3 | Global errors |
|---|---:|---:|---:|---:|
|Repository|87840|16157 / 79 / 0|0 / 0 / 0|0|
|Uniform|30720|589 / 1 / 0|0 / 0 / 0|0|

Errors count unequal unordered top-five sets against dense FP32. Global
uses no bank pruning. The new documents share code patterns with calibration.
These tests do not establish generalization to other checkpoints or timing.
