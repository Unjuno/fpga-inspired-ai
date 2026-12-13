# Stage 25 — Streaming AdamW / batched descriptor dispatch

## Result: optimizer-local speed PASS, joint criterion FAIL

Preregistered on main in 828fc8cc3315ac6d4adb82e1e7c68a3e6985431f. Exact executed source Git blobs: bench.py b52a5b96caa6cb90850e9e8f3ad77ee0af2fa890, stream.cpp 1859bfb9f05ad95477d9f60c8c2fe5575fb0caa9, protocol.md 2a2c2c25f5cdd39a3d063da393a4c2f0665f1697. Dependencies Stage 18 run.py 779d39314c033f8f30f65230dcf3da60598bf5ab and Stage 22 bench.py c626fc1191865bb2b3d9d6d867241657ef4fe18a checked locally. No post hoc threshold change. Five complete independent per-seed processes, no failed seed or retry. 1,000 optimizer-only timings, 25 training runs, 2,000 training steps with optimizer timings. Same model initialization/batches within seed, no test-based selection. Training from initialization, not adaptation of pretrained weights.

## Implementation

The C++ kernel updates parameter, first moment and second moment in one contiguous pass using the AdamW real-arithmetic recurrence, with per-parameter bias correction and decoupled weight decay. Scalar factors computed once per active step count; no approximate reciprocal/sqrt, no fast-math. G++ auto-vectorization verified via `vsqrtps` / `vdivps` in simd_evidence.txt (diagnostic disassembly excerpt, not hardware counter evidence). Single and batch share identical kernel; batch calls C++ once for all active descriptors. CPU FP32, contiguous dense gradients and disjoint buffers, 56-byte ctypes descriptor ABI on this x86_64 system. No generic production optimizer interface, sparse, AMP, AMSGrad, capturable, higher-order differentiation, optimizer checkpoint/resume or GPU support. PyTorch fused already implements fusion, so no novelty or measured memory traffic reduction claim.

## Timing

AMD EPYC 9V74, pinned logical CPU 0, one thread, uncontrolled clock; Python 3.13.5, PyTorch 2.10.0+cpu, G++ 14.2.0. Flags `-O3 -mavx2 -mfma -fno-math-errno -ffp-contract=off`. Model shape 446112 parameters across 20 tensors; synthetic 4194304 across 64 tensors of 65536 elements. Four warmups, 20 randomized interleaved measured optimizer calls per shape/mode/seed, constant gradients shared read-only, no gradient allocation or optimizer state initialization in timers. Training 80 steps, B4 T64, same packed model as Stage 22, same minibatches and AdamW hyperparameters, clipping included, 6144 test predictions. All optimizer states preallocated before timing in all modes; compiled library loading excluded. Whole training timing includes learning rate setting, zeroing, backward, clipping and optimizer. Individual optimizer timer includes dispatch/descriptor construction and version counter updates. Paired reduction is median across seeds of 100*(1-candidate/reference); marginal latency medians are separate.

| Mode | Model micro ms | 4M micro ms | Model optimizer ms/step | Full training ms |
|---|---:|---:|---:|---:|
| loop | 1.211282 | 8.638286 | 1.446602 | 1434.847 |
| foreach | 1.098626 | 13.618219 | 1.323953 | 1379.656 |
| fused | 0.410434 | 3.090227 | 0.591843 | 1415.854 |
| stream_single | 0.328271 | 2.899938 | 0.375913 | 1379.705 |
| stream_batch | 0.290453 | 2.638369 | 0.337940 | 1316.729 |

Primary batch vs fused paired reductions: model micro 28.609% (26.746–32.402%, 5/5); 4M micro 15.555% (12.127–18.374%, 5/5); optimizer in training 42.900% (39.520–44.524%, 5/5); full training 7.151% (-8.779–9.851%, 4/5). Both micro criteria PASS. Full training criterion FAIL (one seed slower). NLL max abs paired difference 0.000052502 nat/token vs 0.005 limit, PASS. Overall FAIL. Optimizer-local outcome is useful but cannot attribute full training improvement to this kernel: fused optimizer accounts for median 3.482% of total training time; replacing only measured optimizer sum gives a counterfactual total reduction of median 1.533% (1.128–1.588%). This is a diagnostic holding nonoptimizer timing fixed, not a measured full-system result. Nonoptimizer timing variance, scheduling and possible floating-point trajectory differences are unresolved. Five seed blocks, one full run per mode per seed; no confidence interval or combined standard uncertainty estimated.

## Numerical audit

All five independent FP64 reference audits (40 varying steps, 5 odd/small sizes, missing/zero/tiny/large gradients) passed. Maximum weight abs error 1.9697461e-6; custom maximum relative L2 for weight 3.66023e-7, first moment 4.08491e-6, second moment 3.99184e-7. No NaN/Inf in compared values. Missing-gradient weights, moments, and step counters unchanged; actual update counts matched reference. Micro final weights vs fused max abs 1.1920929e-7. All 25 training runs reached 80 optimizer steps per tensor. Real-arithmetic equivalence, not bit-exact FP32 or proof of long-run convergence. No peak memory/RSS, measured DRAM traffic, energy, GPU or physical FPGA; no model checkpoints saved. Reproducibility confined to recorded backend and corpus. User did not prescribe model scale, seeds, or thresholds; chosen as exploratory protocol.

## Reproduction

From repo experiments/stage25 with Stage 18/22 present, install CPU PyTorch 2.10.0, numpy and threadpoolctl, Python 3.13.5, G++ 14.2.0 and AVX2-capable CPU. Choose a permitted core instead of 0 if necessary. `sha256sum -c SHA256SUMS` verifies the archived source and data; run `python summarize.py` to regenerate summaries. For a fresh measurement (overwrites seed JSON; use a fresh checkout):

```sh
for s in 2501 2502 2503 2504 2505; do
  taskset -c 0 python bench.py "$s" > "seed_$s.log" 2>&1 || exit 1
done
python summarize.py
```

Each seed JSON contains exact environment, corpus manifest, audit maxima, raw micro timings, learning curves, NLL and per-step optimizer timing. Raw logs are preserved. `measurements.tar.gz` contains original source and data, excluding the compiled shared library, transfer files and caches. Source `stream.cpp` is compiled by the script. Next: a registered factorial test of combining optimizer streaming with periodic gradient gating, checking actual retained update quality and whole-system timings; optimize bottlenecks rather than assume local wins compose.
