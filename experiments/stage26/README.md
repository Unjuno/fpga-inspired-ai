# Stage 26 — Factorial training co-design

Preregistered commit dbe7d2b753129719eddbb0396b26a292d3abf797. All executed source/dependency Git hashes matched the protocol. Five paired seeds 2601–2605, AMD EPYC 9V74, CPU FP32, pinned logical CPU 0, single thread, uncontrolled clock, Python 3.13.5, PyTorch 2.10.0+cpu, GCC 14.2.0, Stage25 compilation flags. Same Stage18/22 packed 446112-parameter transformer, B4 T64. 280 shared pretraining steps per seed, eight factorial modes of 180 adaptation steps and short control of 165 steps, same paired batches/initialization, randomized mode order, fixed 6144 test predictions. 45 completed trials, 8025 adaptation/optimizer timing records and 1400 pretraining steps. First attempt at seed2601 timed out after seven modes; excluded incomplete attempt, restarted from initialization, then all five seeds completed sequentially. No change to code or protocol after preregistration.

Bits G/R/O: periodic one-of-three FFN gradient gating, selective recomputation with needs_input_grad, batched streaming AdamW. 000 strong baseline (packed, native GQA, ordinary autograd, fused AdamW), 111 primary. G changes update rule; R/O preserve real-arithmetic updates conditional on G, not necessarily bitwise FP32.

## Results

| Mode | Median paired time reduction | Retained storage reduction | Median paired NLL delta | Faster seeds |
|---|---:|---:|---:|---:|
| 000 | 0% | 0% | 0 | reference |
| 001 | 5.67% | 0% | 0.000000417 | 4/5 |
| 010 | -0.42% | 13.35% | 0 | 2/5 |
| 011 | -5.05% | 13.35% | 0.000000417 | 1/5 |
| 100 | 0.34% | 6.68% | 0.012808 | 3/5 |
| 101 | 6.71% | 6.68% | 0.012814 | 5/5 |
| 110 | 4.87% | 13.35% | 0.012808 | 4/5 |
| 111 | 1.61% | 13.35% | 0.012814 | 4/5 |
| short | 13.03% | 0% | 0.015127 | 4/5 |

Positive time reduction is faster; paired medians are not ratios of marginal medians. Primary 111: max NLL increase 0.042659521 <=0.05 PASS; same-gate max absolute NLL change from R/O 0.002582262 <=0.005 PASS; saved storage median reduction 13.35399972%, lower all five PASS; adaptation speed median 1.60521574% (range -1.490933 to +10.264142), 4/5 faster, FAIL. Overall FAIL. Including common pretraining, total training reduction median 0.5710%. No substitution of secondary modes.

Storage overlap: baseline 8833668 bytes; G saves 589824, R saves 1179648, G+R saves exactly 1179648, not their sum. Saved nonparameter backing storage for backward at three initial phases, not peak memory or physical traffic. 111 vs 110: optimizer time reduction 42.1030% (36.3272–52.5839%, all five faster), adaptation reduction -0.9310% (2/5 faster). Holding nonoptimizer time fixed gives isolated optimizer contribution median 1.2834% total, not 42.1%. 101 exploratory: 6.7097% median speedup (1.9432–15.1386, all five faster), NLL max increase 0.0426595. Adding R to 101 saves 7.1547% of its retained storage but slows training median 4.2389%, all five slower; NLL unchanged. Do not declare post hoc winner. 111 vs short at approximately matched linear MAC budget (difference 0.063%, excludes nonlinear/attention mixing/optimizer costs): median NLL increase 0.00429224 (1/5 better), median time reduction -9.7364% (2/5 faster). No demonstrated advantage over short on time or quality. R/O conditional time ratio-of-ratios interaction medians +15.1195% (G=0), +6.9809% (G=1); positive denotes slower than independent multiplicative prediction. Ranges include negative values, so descriptive rather than causal.

Audit: ten active gradient/loss comparisons exactly zero absolute and relative L2 differences; missing gradients match. Profiler 6/4 aten::mm calls for full/gated in both backward routes. Stage25 FP64 optimizer stress audit max weight abs error 2.137413e-6, max relative L2 error 1.334886e-6; missing-gradient weights, moments and counters invariant. All per-parameter step counters verified. R final weights match corresponding ordinary autograd exactly; O can accumulate roundoff (max final same-gate weight abs difference 0.0417222 in seed2601), so quality acceptance is not proof of bitwise equivalence. No long-term convergence, pretrained large-model, GPU, FPGA, peak RSS, DRAM bandwidth, energy or statistical superiority claims. Frequency uncontrolled; one adaptation timing per cell/seed; combined uncertainty not estimated.

## Archival status

Four CSV files are exact local originals (Git blob hashes verified). The manifest is an exact matching blob. Local measurements.tar.gz SHA-256 76c25c843df9e2bfc385bacdd74f39589ce036df497712d09f3d489f4bea2baf, Git blob hash 96aa1868823b6bf0443290ad9cb398013fe74aa8, 56827 bytes, contains all five seed JSONs, 8025 optimizer timings, audits, logs including incomplete attempt, code, report, environment, SHA256SUMS and summarizer. Independently extracted, all 24 listed files verified, regenerated summaries and hash verification passed. Transfer of archive/source snapshot through conversation-file connector is currently blocked; raw archive and full local report are not yet mirrored in GitHub. This README is a concise repository report; source and protocol already committed. Re-run with taskset -c 0 python bench.py 2601 (repeat for all five seeds, adjust to permitted CPU). Next: validate constrained Pareto selection on independent seeds and larger/pretrained models, using validation rather than test selection. Consider 001 and 010 for exact-rule/local benefits and 101 only as an exploratory candidate; retain strong short control.
