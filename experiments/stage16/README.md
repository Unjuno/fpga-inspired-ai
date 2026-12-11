# Stage 16 — EDA-inspired mapping on a modern RoPE / GQA / SwiGLU decoder

**Scope:** exploratory CPU experiment, not a production LLM benchmark or a novelty claim. A 446,112-parameter decoder uses RMSNorm, RoPE, grouped-query attention (4 query heads, 2 KV heads) and SwiGLU. A train-only mixed word/character vocabulary has 2,048 entries, not BPE. Data is generated locally from CPython standard-library docstrings with deterministic module-level train/validation/test splits; hashes and vocabulary are archived, not the source corpus. 3 seeds, 280 pretraining + 40 adaptation steps, B=4, T=64, 71,680+10,240 tokens per model, 3,072 test-token predictions per seed.

## Main results

- 14 individual approximate mappings per seed, plus validation-selected joint mapping; 70 quality rows overall, 42 candidate-calibration rows, 462 timing-condition rows and 93 audit rows. These rows are not independent experiments.
- Joint mapping chooses half-width nonlinear FFN or equal-budget hybrid nonlinear/low-rank FFN, plus calibrated rotary-pair pruning and per-KV-group value PCA. Retains original RoPE frequencies for selected pairs and original attention scale. Compared to the original **GQA** baseline: 446,112 -> 321,696 parameters, 248,832 -> 124,416 block linear MAC/token, 288 -> 144 cache scalars/token. Block MAC excludes vocabulary, attention across positions, norm and data movement.
- Test NLL change after equal 40-step adaptation: -0.004264, -0.008953, +0.001004 nat/token (paired with dense teacher also adapted). Median PPL 32.040 vs dense 32.176. A D=80, 337,200-param conventional scratch control achieved median PPL 29.284; it beats the joint model in 2/3 paired trials. No general quality or end-to-end training superiority established. Joint choices were made only with validation data. Conversion timing excludes the validation forwards; no claim that searching is free.
- Before adaptation, value PCA alone: median paired NLL increase 0.00003; half-width FFN magnitude selection -0.00036; random half-width selection +0.06343. Rotary-pair selection by activation-based score +0.03589 vs prefix +0.07695. Joint rotary/value mapping +0.03597 vs mean-pooling to MQA +0.18730 at the same logical cache size. This is a post-training screening result, not an intrinsic MQA limitation.
- Exact rewrites: projection concatenation, RMS gain folding, complex rotary multiply, native PyTorch GQA, grouped matmul decode. Mathematical equivalence (real arithmetic), not bit-exact FP32. 0 argmax disagreements in recorded audits; max logit error 7.153e-6, max cached-vs-full error 6.676e-6; causality max error 0. Audits of approximate mapped models compare each to its own uncached version, not to the dense teacher.
- Extra timing: at B=4, context=1024, joint packed/native decode 31.07% median paired reduction vs original unpacked expanded GQA; **18.84%** vs a packed/complex/native dense GQA baseline (all three seeds improved, range 11.72–19.64%). At B=1, context=1024, reduction vs strong baseline 6.90%; at B=1, context=256, median -2.23%, i.e. slower. Prefill B=1, T=1024: 17.74% reduction vs strong baseline. Extra timings use pre-adaptation compressed weights; post-adaptation quality is a separate measurement. T=256/1024 timing inputs are synthetic and beyond training context; not long-context quality evidence.

## Reproduction

Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pandas and threadpoolctl. CPU AMD EPYC 9V74, FP32, 1 Torch/OpenMP/OpenBLAS thread, clock not fixed, eager CPU SDPA. No GPU/FPGA. No hardware counters, peak RSS or energy measurements in this stage. Static KV buffers in all decode arms; no claim of physical memory traffic reduction based on logical bytes alone.

```sh
for s in 1601 1602 1603; do
  python experiment.py --seed "$s"
done
for s in 1601 1602 1603; do
  python extra.py --seed "$s"
done
python summarize.py
```

`protocol.md` predates primary run, `protocol_extra.md` predates implementation run. `raw.csv` and `summary.csv` are quality and paired summaries, `search.csv` is validation selection data, `timings.csv` and `extra_timings.csv` are per-condition latency quantiles, `timing_summary.csv` is paired aggregation. `checks.csv` and `extra_checks.csv` contain equivalence/causality audits. Checkpoint `dense_1601.pt` is baseline before adaptation; `joint_selected_1601.pt` is selected joint model after 40 adaptation steps. Construct the latter from the baseline and the archived selected configuration (ff_hybrid, joint_score), using `corpus()`, seed 1601 calibration windows and `convert()`; assign the converted attention submodules, then `load_state_dict(torch.load(..., weights_only=True))`. Only representative weights are included. The base-model pretraining cost has not been eliminated by post-training compression. Confidence intervals are not inferred from repeated windows or timing repetitions as independent seeds.

## Next direction

Expand to a small real pretrained decoder (RoPE/GQA/SwiGLU, BPE), with an accessible checkpoint and independent held-out natural-text and reasoning tasks. Apply EDA-style cut enumeration, equivalence-preserving graph rewriting, latency/quality-aware mapping and calibration-driven don't-care pruning. Compare against strong fused baselines and existing structured pruning, MLA and quantization methods; discard methods without net advantage. Separately test smooth operator morphing that preserves optimization dynamics; stage 15's abrupt reconfiguration failed its joint criteria.
