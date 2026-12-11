# Stage 10 — programmable routing for small autoregressive Transformers

## Scope
FPGA-inspired configurable routing applied to software language models, not FPGA execution. CPU-only, character-level decoder, 3 blocks, D=48, H=96, four attention heads, T=48, V=128, batch=8. Seeds 801–803. Checkpoints are from Stage 8; dense_*.pt are the initial models used here. No external dataset downloads. Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, one torch/OpenMP/OpenBLAS thread. CPU AMD EPYC 9V74, clock uncontrolled. Reproduce with the matching Python standard library and packages.

## Reproduction
```
cd fpga_ml_stage10
python run.py
python packed.py
```
`base.py` constructs corpus by hashing top-level standard-library modules into disjoint train/validation/test groups; `prior_manifest.json` is the preceding corpus manifest. Both scripts compare split hashes. `run.py` uses 120 continuation steps per variant, same minibatches per seed. Six modes: dense, static48, flat_frozen (fixed router), flat_learned (two groups of 48 hidden units, top-1), shared_learned (24 shared units and one of three 24-unit groups), skip_learned (whole FFN or bias only). Straight-through hard routing uses dense masked computation in training; sparse grouped computation is used in inference. Skip calibration uses validation data. MAC counts include router matrix multiply, not indexing, activations, bias, memory transfers, Attention, or the output head. Counts are inference-only.

## Acceptance conditions
Non-dense mode qualifies on quality/cost if its held-out mean NLL gap vs same-seed dense <=0.05 nat/token and FFN+router MAC ratio <=0.55. Overall pass additionally requires prefill AND decode median times <=0.95 of dense. All 3 seeds pass quality/cost for static48, flat_frozen, flat_learned and shared_learned; none pass all conditions. Skip fails quality. This is not a statistical equivalence test. Training/validation/test windows overlap within their own splits; seeds and reused corpus are not independent replications across domains. Baseline data are reused for follow-up engineering comparisons.

## Packed export
`packed.py` precombines the shared and chosen hidden units into one contiguous FFN per route, copying their original weights and combining output bias once. No learning or test-driven selection. Packed branches duplicate shared weights and biases; model storage increases. Compare same checkpoints, random inputs (not for language quality), and held-out text. Tests verify FP32 max absolute logit difference <3e-4; actual max 1.1444091796875e-5; no argmax disagreements in 110592 evaluated token positions. Not a universal proof or bitwise equality. Timing includes routing and dispatch, excludes cache construction, uses randomized interleaving, 8 warmups and 61 repetitions per condition. Prefill B=1,8,32; decode B=1,8, 47 cached tokens. This is a small eager PyTorch implementation, not a comparison against optimized MoE kernels, compiled runtime, GPUs, or a large pretrained LLM. Relative speed changes are medians of paired seed-specific ratios, not ratios of medians.

## Files
- `raw.csv`, `routes.csv`, `checks.csv`, `timings.csv`: 18 model results, route counts, consistency checks and raw timing samples.
- `packed_results.csv`, `packed_checks.csv`, `packed_timings.csv`: inference export results, numerical checks and timing samples.
- `trained_*.pt`: trained models, includes mode, seed, state_dict and calibration order; `packed_*.pt`: exported models. To load packed weights, construct a packed architecture from the corresponding trained model using `packed.load` then `packed.pack`, and load the exported state_dict.
- `run.log`, `packed.log`, `environment.json`: execution records. Original aborted attempt failed in reporting with KeyError; `run.log` records successful rerun. This ZIP excludes abandoned first-attempt weights and Python caches.
