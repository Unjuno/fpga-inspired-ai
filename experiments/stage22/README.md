# Stage 22 — Periodic FFN weight-gradient gating

## Result: actual weight-gradient computation removed; primary joint criterion FAIL

Preregistered source and criteria in main commit `c3b469ff7b25d0da0b37ca73f6dec589e74b68a9`. This is a small-model adaptation experiment, not a production LLM or FPGA benchmark. FPGA multi-cycle scheduling / clock gating motivate periodic weight updates; FreezeOut (arXiv:1706.04983), LISA (arXiv:2403.17919, NeurIPS 2024) and block-coordinate optimization are related prior art; no novelty claim. All modes preserve full forward and input-gradient propagation. No parameter reduction. Inactive FFN weights have `requires_grad=False`, except postmask1, which computes and discards inactive gradients before clipping and AdamW. The latter controls for changing the update schedule. Inactive AdamW moments, step count and weight decay are skipped. No LR compensation. All arms use packed QKV and gate/up, native PyTorch GQA, fused AdamW and foreach clipping.

AMD EPYC 9V74, CPU FP32, one pinned logical CPU 0, one thread, uncontrolled clock, PyTorch 2.10.0+cpu, Python 3.13.5. The Stage 18 source hash matches the repository; all three corpus splits and dedup count match its original manifest. Five paired seeds 2201–2205, shared 280-step pretrain per seed, six adaptation arms (30 runs), 180 steps except dense165, batch 4 / T64; 6,144 common test predictions per run. Total optimizer steps 6,725 including pretraining. Timed regions include gradient selection, backward, clipping, optimizer; exclude model copy, data preparation, evaluation and per-block summary computation. Record 355 adaptation and 95 pretrain block times (15 steps except final pretrain block), 200 individually timed FFN calls. No candidate selection.

| Arm | Linear training MAC reduction vs dense180 | Median paired adaptation time reduction | Faster / 5 | Median NLL change vs dense180 | Within +0.05 / 5 |
|---|---:|---:|---:|---:|---:|
| dense | 0% | 0% | — | 0 | 5 |
| rotate1 | 8.28% | +9.71% | 3 | +0.011103 | 5 |
| postmask1 | 0% | +11.45% | 3 | +0.011103 | 5 |
| rotate2 | 4.14% | +0.18% | 3 | +0.009508 | 5 |
| static1 | 8.28% | +18.37% | 3 | +0.010374 | 5 |
| dense165 | 8.33% | +10.01% | 4 | +0.017261 | 5 |

Primary rotate1 speed range -6.93% to +23.61%; final NLL increase range -0.004694 to +0.049219. All quality observations pass the predeclared +0.05 screen; not proof of statistical noninferiority. Median adaptation time 2.725 s vs dense 3.183 s (ratios of marginal medians are not paired medians). Only 3/5 faster, so primary joint criterion FAIL despite median >=5%. Shared pretraining + adaptation median paired time reduction 3.80%. Per-seed total time adds the same measured pretrain time, not independent whole-pipeline repeats.

Rotate1 vs postmask1: identical recorded curves, test NLL and all final model parameters (max difference 0) in every seed. Median paired reduction +8.08%, range -25.41% to +10.08%, 4/5 faster. Postmask itself is noisy vs dense and can avoid optimizer work even though weight-grad MACs are unchanged. Do not infer a stable end-to-end speedup. Static1 was a stronger speed median but is not uniformly faster and is not a post-hoc replacement for the primary. Rotate1 vs dense165: median NLL difference +0.002723; rotate1 better in 2/5. The shorter dense run uses 42,240 vs 46,080 tokens and the common 180-step LR horizon; linear MAC estimates differ by about 0.063%. No clear advantage for periodic updates. MAC estimate counts block linear and vocabulary projection forward/input-grad/weight-grad; excludes attention across positions, norm, elementwise ops, optimizer, embedding gather and traffic.

## Computation audit

FFN micro shape N=512,D=256,M=768; 5 seeds, 4 warmups, 20 interleaved timed calls per mode, no optimizer. Profiling each seed confirms aten::mm calls 6 -> 4. Median paired reduction 28.43% (26.10–29.65%), 5/5 faster. Input gradient max absolute error 0. Full decoder audit: loss and active gradients exactly match in recorded comparisons, four inactive weight tensors have no grad, and a previously active then inactive FFN retains bitwise-identical weights and AdamW state. Per-layer update counts checked. Gate and postmask trajectories match, unlike dense: this is an approximate training schedule, not an equivalent transformation of ordinary training. No higher-order or mixed-precision claim. Numerical checks only cover tested inputs. Profiler emitted its standard event-clearing warning; single profile per arm and exit status 0.

## Reproduction

From the repository, with Stage 18 present:

```sh
cd experiments/stage22
sha256sum -c SHA256SUMS
# Extract original raw records in a clean copy of this directory.
tar -xzf measurements.tar.gz
sha256sum -c RAW_SHA256SUMS
python summarize.py
# To rerun from fixed seeds, choose an allowed CPU:
taskset -c 0 python bench.py
python summarize.py
```

Raw JSON records (environment, corpus, all timing blocks, learning curves, quality, audits and micro timing arrays), run log and exit status are in measurements.tar.gz; summary.csv, paired.csv and micro_summary.csv are derived. No binary model weights saved. The experiment has not been independently repeated on another machine. Peak memory, energy, GPU/FPGA, long-term convergence, natural-text pretrained models and combined uncertainty are unmeasured. Next: prioritize an execution-efficient, budget-controlled update schedule on a realistic model; compare importance/gradient-free scheduling with dense matched tokens, MAC and time, and avoid expensive search. Separate exact optimizer-kernel improvements from approximate update algorithms.
