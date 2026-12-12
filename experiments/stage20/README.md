# Stage 20 — Lifetime-aware SwiGLU scheduling

## Result: saved-storage reduction, but primary joint criterion FAIL

Preregistered in main commit `5ca2169238b1b79bede9741ebeeeac98105b3f5f`. The Stage 18 `run.py` dependency was extracted from the original archive; Git blob SHA matches `779d39314c033f8f30f65230dcf3da60598bf5ab`. CPU FP32, AMD EPYC 9V74, single pinned logical CPU 0, PyTorch 2.10.0+cpu, Python 3.13.5, uncontrolled clock. Five seeds 2001–2005, two shapes, four schedules, 12 randomized measurements per condition; 480 raw timings. Full decoder: 20 separate paired training runs of 80 steps (1,600 steps total), same initial weights and minibatches within seed; batch 4, sequence 64; 6,144 test predictions per run. Model has 446,112 parameters (same Stage 18 architecture). Warmup excluded, optimizer and clipping included. See protocol.md for the predeclared criteria.

| Mode | FFN saved bytes (512,256,768) | FFN median paired time reduction | Decoder saved bytes | Decoder median paired time reduction |
|---|---:|---:|---:|---:|
| packed eager | 6,815,744 | 0% | 8,478,212 | 0% |
| standard checkpoint | 524,288 | -26.83% | 6,118,916 | -16.09% |
| selective | 3,670,016 | -2.20% | 7,298,564 | -0.85% |
| full custom | 524,288 | -24.32% | 6,118,916 | -8.36% |

Positive reduction denotes faster. Selective removes 46.15% of saved FFN storage but 13.91% of decoder saved storage, below the preregistered 15% threshold. Decoder slowdown median 0.85% (paired time reduction range -10.90% to +3.01%, only 2/5 faster). Thus H FAIL; separate speed criterion FAIL. The custom full schedule reduces saved storage by 27.83% in the decoder, at median 8.36% slowdown; not substituted post hoc for the primary schedule. It has a lower median slowdown than standard checkpoint here; this is not proof of superiority on other workloads or statistical significance.

## Accuracy

Both custom schedules passed double-precision finite-difference gradcheck. All 40 micro conditions yielded zero maximum absolute and relative L2 differences in output and all three first-order gradients against packed eager. All five seeds had exactly matching logged learning losses (every tenth step) and final test NLL across the four modes. The custom backward is only first-order and CPU FP32 here; no higher-order, AMP, GPU or hardware equivalence claim. A warning about converting a requires-grad tensor to scalar in cmp() occurred in the untimed comparison; run exited successfully. It does not affect gradients or measured timings. No checkpoint binary was saved in this stage; initialized from fixed seeds and code.

## Interpretation and limitations

Transfer of lifetime-based scheduling and storage reuse, not a claim of novel checkpointing or a hardware FPGA implementation. `saved_tensors_hooks` records unique backing-storage bytes of tensors saved for backward during forward (excludes parameter storages; includes inputs and other saved tensors). It is not peak memory or RSS; transient backward allocations and allocator behavior are not measured. Small model, one CPU, few steps, no natural-language pretrained LLM or convergence guarantee. Actual device performance and combined uncertainty not established. Measured times are paired by seed, not 480 independent models. A useful next experiment is exact derivative kernel fusion or recomputation policy with a measured memory budget, using a stronger compiled/fused reference and larger models.

## Reproduce

Run from `experiments/stage20`: `taskset -c 0 python experiment.py` (choose permitted CPU), `python summarize.py`. Dependencies: PyTorch 2.10.0 CPU, numpy, threadpoolctl. Stage 18 `run.py` provides the LM and corpus; exact source hashes and dataset split manifest saved. `micro.json` includes individual timing arrays and per-condition errors; `training.json` includes total time, saved bytes, test NLL, and learning loss every tenth step. `summary.csv` is derived; `run.log` is original log.
