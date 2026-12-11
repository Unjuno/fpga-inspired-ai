# Stage 15 — CPU confirmation: progressive circuit reconfiguration

This is a separate confirmation of stage 15 on Intel Xeon Platinum 8573C, not a replacement of the existing AMD stage-15 archive. Hypothesis: start dense, replace operators during learning, and reduce total cost without losing predictive quality. This is a software analogy to FPGA partial reconfiguration, not FPGA deployment.

## Protocol

36 models: D=168/N=3 and D=288/N=6, seeds 1501–1503, 120 steps, batch 2, 64-token context, vocab 2048, 15,360 training-token positions and 4,096 final test-token positions per run. Same corpus splits as stage 14, verified by SHA-256. Train-only calibration; validation-only selection; test held out. Methods: dense, matched narrow dense, mapped_scratch, late (step 96), progressive (steps 24/48/72), guarded (candidate selection at 24/48/72/96). All target architectures share rank D/4 latent KV; first third dense FFN, remaining FFNs rank D/4 affine. AdamW optimizer state is retained for unchanged parameters; new factors get fresh states. No forced guarded completion. All comparison models use FP32 and one CPU thread. Initial cold-start pilot revealed lazy initialization and timing variance. The protocol was amended before the 36-run confirmation to include a common disposable three-step warm-up and CPU affinity 0; the pilot is separately archived in the full ZIP.

## Results: FAIL for joint training-efficiency hypothesis

| D | Method | Params | Median PPL | Median train+conversion s | Paired time reduction % | Joint pass / 3 |
|---:|---|---:|---:|---:|---:|---:|
| 168 | dense | 1,070,328 | 49.488 | 2.433 | 0.00 | 0 |
| 168 | guarded | 766,248 | 50.413 | 2.576 | -5.42 | 0 |
| 168 | late | 766,248 | 52.126 | 2.588 | -6.36 | 0 |
| 168 | mapped_scratch | 766,248 | 47.932 | 2.053 | 15.63 | 2 |
| 168 | narrow | 762,008 | 55.146 | 1.998 | 17.90 | 0 |
| 168 | progressive | 766,248 | 50.807 | 2.474 | -1.75 | 0 |
| 288 | dense | 4,664,448 | 54.676 | 9.903 | 0.00 | 0 |
| 288 | guarded | 2,878,848 | 53.092 | 10.135 | -3.74 | 0 |
| 288 | late | 2,878,848 | 54.402 | 9.840 | -1.29 | 0 |
| 288 | mapped_scratch | 2,878,848 | 52.991 | 7.067 | 27.25 | 0 |
| 288 | narrow | 2,845,040 | 49.936 | 6.654 | 32.83 | 0 |
| 288 | progressive | 2,878,848 | 53.725 | 9.741 | 12.31 | 0 |

Progressive and guarded reached the target in all six trials each, but passed all four criteria in 0/6 each: target attained, test NLL no more than dense +0.05 nat/token, training time at least 10% below dense, and test NLL no worse than matched narrow. Guarded accepted all 18 selected swaps, so this experiment did not establish the value of rejection. Maximum immediate accepted guarded NLL increase was 0.000701 nat/token. This is not proof of functional equivalence or future quality. All 42 rollback checks had zero validation NLL difference. There were 36 distinct final cached-vs-full logit checks, all matched argmax, maximum error 7.15256e-6; 72 timing records (prefill/decode per model). Total measured setup+training+conversion 209.787 s; full confirmation script 248.682 s. Inference time includes a single decode at 64-token context with preallocated cache and excludes prefill and folding. Peak RAM, power, GPU/FPGA, larger pretrained models, reasoning, equal-time learning and long-context quality remain untested. Logical Forward MAC counts exclude conversion/evaluation, backward, optimizer and memory costs. Timings are exploratory and noisy; CPU clock uncontrolled. Seeds and sampled windows overlap across sizes, so trials are not independent statistical confirmations.

## Reproduction

Requires matching CPython standard library (hash checked), Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, threadpoolctl. Run from this directory:

```sh
taskset -c 0 python -u experiment.py --sizes 168 288 --seeds 1501 1502 1503
```

If CPU 0 is unavailable, choose an allowed CPU and record it; timing will differ. Corpus generated from installed Python docstrings, not redistributed. `base.py`, `common.py`, `mapping.py`, `scale.py` are inherited stage14 helpers. `protocol.json` documents the fixed criteria and timing amendment. `raw.csv`, `curve.csv`, `events.csv`, `audit.csv`, `timings.csv`, `criteria.csv`, `summary.csv`, `environment.json` and `run_confirm.log` are the main result files. Individual CSVs are also in the full downloadable archive, as are representative checkpoints and the cold-start pilot. Use torch.load(..., weights_only=True). The repository text import is distinct from the full local ZIP.

## Next

Test a cheaper, function-preserving reconfiguration path: initialize the compressed branch as a residual correction, decay the dense branch gradually, and remove it only when residual error is sufficiently small. Compare at identical final inference budget and equal total time against scratch and narrow baselines. Do not treat the current failure as evidence of a new superior model.
