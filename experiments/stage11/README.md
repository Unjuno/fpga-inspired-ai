# Stage 11 — FPGA-inspired exact conditional computation at the language-model output head

## Reproduction
Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, GCC 14.2, x86-64-v3, C ABI. One Torch/BLAS/OpenMP thread. CPU AMD EPYC 9V74. No FPGA or GPU. Clock uncontrolled. Prior dense weights are from Stage 10; included in `prior/`.

```sh
cd fpga_ml_stage11
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC head.cpp -o head.so
python run.py char
python run.py lexical
python sliced.py
python followup.py
```
`base.py` regenerates the Python standard-library docstring corpus, checking hashes against `prior_manifest.json` for train/validation/test. Lexical vocabulary (2048 tokens) is constructed only from train, using regex word/number runs and ASCII fallback (not BPE). Three new 3-layer, D=48, H=96, T=48, four-head, tied-embedding models are trained 240 steps, B=8, AdamW lr=0.003, seeds 1101–1103. Character models from Stage 10, seeds 801–803. `run.py` paths were adjusted after the experiment to use the identical prior weights packaged here instead of the adjacent stage10 folder.

## Exact integer semantics
Only the output head is quantized. Symmetric max-abs quantization, one global weight scale, one positive input scale per token, zero-point 0, nearest-even rounding, bit widths 4/6/8. Stored weights and activations int16, accumulation int32; interval and squared bounds use integers, latter int64. This is a reference implementation, not packed INT8/INT4 or a hardware benchmark. The maximum absolute integer dot is 48*127^2=774192; prefix bounds fit int32 and squared Cauchy bounds fit int64. The bias-free tied output head and shared positive score scale are necessary for the exact ranking comparison. Greedy and unordered top-k set only; ties resolved by ascending token ID. No guarantee for FP32 or unconstrained softmax/top-p. For top-k sampling, exact selected logits still need to be computed.

Modes: 0 full bit-serial; 1 bound-based adaptive bit-serial, prune only if upper < kth lower; 2 three bit planes then direct exact dot of survivors; 3 direct integer dot. Bit-lane ratio counts active rows times dimensions per plane, normalized by full serial; not MAC count or wall time. Actual bit-add count, bound checks, refinement terms separately recorded. `sliced.py` computes exact prefix dot products using a train-only dimension permutation, fully evaluates k provisional candidates, then prunes others using squared Cauchy-Schwarz upper bound, no sqrt. Integer MAC ratio excludes control, bounds, data movement. For each prefix length 8/16/24/32/40 all test sets match the independent NumPy stable ranking. `followup.py` selects prefix only on validation set and tests on fresh sampled test windows (may overlap earlier windows within the same held-out corpus). Greedy rollouts start on 8 held-out prompts per model, 16 steps, no cache. Compare exact quantized output selection vs adaptive and FP32.

## Timing / statistics
Output-head kernel only, not Transformer end-to-end. C++ wrapper processes 128 sampled inputs sequentially, per-token times from 11 randomly interleaved repetitions, one warmup per method, excluding quantization, weight packing/permutation and metadata creation, including output and stats arrays, candidate selection, bounds, allocation and Python-to-C call amortized over the batch. Direct method is compiled C++ integer dot, not optimized vendor GEMM. All reported median values aggregate three seeds, not independent documents. Stage 11 exploratory thresholds and configurations were chosen by the assistant; no preregistered hypothesis test or combined standard uncertainty. Reused corpus and overlapping windows, only 6 small models; no large LLM, BPE, GPU, FPGA resource or energy measurement.

## Results and checks
`char_quality.csv`, `lexical_quality.csv`: NLL and accuracy on complete quantized logits and FP32 agreement. `*_work.csv`: 216 rows across both models, 414720 position/configuration/method comparisons, all exact against integer NumPy ranking. 9180 independent randomized checks (same checks rerun in both scripts), sliced checks 2013 additional randomized cases. `sliced.csv`: 108 prefix/k/seed rows, 172800 exact comparisons for nontrivial prefix cases. `validation_selected.csv`: 13824; all selected prefixes match. `rollouts.csv`: 48 prompts, 768 generated decisions, no differences between integer greedy paths. `*_timing.csv`: medians and p10/p90, microseconds/token. The lexical run wrapper reported timeout after emitting DONE; CSVs/checkpoints were complete and successfully loaded in follow-up. The CPU adaptive methods remain slower than direct integer computation. No efficiency claim for large LLMs.
