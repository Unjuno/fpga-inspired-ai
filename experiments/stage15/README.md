# Stage 15 — Progressive circuit reconfiguration during Transformer training

Question: can a model begin with dense Transformer blocks and gradually replace them with shared latent KV and low-rank affine FFNs, preserving quality while reducing total training cost? This is a training-time software analogy to FPGA partial reconfiguration. Not a hardware experiment.

## Result: exploratory FAIL

30 models / 5 paired initialization conditions completed. Both progressive and adaptive-order arms satisfied the four pre-specified joint criteria in **0/5** trials (required >=4/5). All compared compressed arms ended with identical target architectures at each scale. The adaptive arm's candidate evaluation cost dominated. Conversion-time validation NLL deltas across 35 events ranged from -0.00796874 to +0.000563105 nat/token; this local validation stability did not guarantee later training quality. At D=168, mapped scratch had the best median PPL; at D=288, the narrow dense model had the best median PPL. No progressive or adaptive arm beat one-shot on both final NLL and primary time in any of the five paired trials. No claim of novelty or general superiority.

| D / layers | Mode | Final params | Median test PPL | Median train+reconfig seconds |
|---|---|---:|---:|---:|
| 168 / 3 | dense | 1,070,328 | 52.892 | 2.909 |
| 168 / 3 | narrow | 762,008 | 52.893 | 2.280 |
| 168 / 3 | mapped | 766,248 | 49.297 | 2.376 |
| 168 / 3 | oneshot | 766,248 | 53.419 | 2.709 |
| 168 / 3 | progressive | 766,248 | 53.789 | 2.535 |
| 168 / 3 | adaptive | 766,248 | 54.675 | 2.961 |
| 288 / 6 | dense | 4,664,448 | 54.598 | 9.653 |
| 288 / 6 | narrow | 2,845,040 | 52.343 | 6.989 |
| 288 / 6 | mapped | 2,878,848 | 54.518 | 6.706 |
| 288 / 6 | oneshot | 2,878,848 | 54.085 | 8.966 |
| 288 / 6 | progressive | 2,878,848 | 54.003 | 8.812 |
| 288 / 6 | adaptive | 2,878,848 | 53.101 | 12.779 |

D=168: three seeds; D=288: two seeds. Median paired time reductions and forward MAC accounting are in summary.csv; `criteria.csv` records per-trial pass/fail. The 30 trained-model cache checks matched argmax; maximum logit difference 4.7684e-6, future-token causality check max difference 0. Adaptive candidate rollback was checked at every selection. Those checks do not imply functional equivalence of the approximate structural compression itself.

## Reproduce

Python 3.13.5, PyTorch 2.10.0+cpu, NumPy, threadpoolctl. The CPU was AMD EPYC 9V74, one Torch/OpenMP/OpenBLAS thread, FP32, frequency uncontrolled. Data consists of the same Python standard-library docstrings, vocabulary and module splits as stage 14; corpus hashes are checked before training. The source corpus is generated locally, not redistributed. A matching CPython installation is required for the hash check. The archived `base.py`, `common.py`, `mapping.py`, and `scale.py` are inherited helpers. `progressive.py` is the new experiment. Run `bash run.sh` then inspect `raw.csv`, `curve.csv`, `events.csv`, `checks.csv`, `summary.csv`, and `criteria.csv`. The saved adaptive checkpoint is a representative state dict (not all 30 checkpoints); use `torch.load(..., weights_only=True)`.

See protocol.md for criteria written before execution. All runs use 18,432 training tokens, 3,072 final test-token predictions per arm. Test windows can overlap; the five trials share the corpus and two seed labels across sizes, so are not fully independent. The training primary time excludes common monitoring and final evaluation, includes all reconfiguration and selection. Forward-MAC is a logical proxy: causal attention, linear projections and vocabulary projection; extra forward passes are counted separately; SVD/ridge solves, backward, optimizer, actual memory and energy are not captured by this proxy. Reported wall time includes monitoring and final test but excludes model construction. No fixed-time or equal-total-FLOP comparison. Model shapes/learning rates and thresholds are investigator-selected. No GPU/FPGA benchmark or large pretrained LLM claim.

## Next hypothesis

Use function-preserving initialization of new low-rank paths, selective optimizer state transfer and a small validation probe to reduce conversion cost; compare against direct training at matched total time and final inference budget. Do not assume that an apparently redundant operator can be removed without changing its future learning trajectory.
