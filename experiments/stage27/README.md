# Stage 27 — Constrained design-space selection

## Outcome: the historical policy generalizes to new seeds; online pilot search fails the joint practical criterion

Preregistered on main in `4aef52296121ba2982c41345c55da9175e274d3d`, before any Stage27 measurements. Exact executed `bench.py` blob fcf2611408d61157460d754218df03289e15dbcc, protocol blob 29b01d70d2c8eea985f5008613abbb40d6cbc1f5. Dependency hashes matched Stage26 protocol; historical paired.csv blob 5a184971eaaf29c9ac6ac89fb27044c128b6432d. G/R/O are one-of-three periodic FFN weight-gradient gating, selective recomputation with conditional backward, batched streaming AdamW, respectively. Candidate set: all eight combinations plus 165-step dense short control. 000 is packed native GQA, ordinary autograd and PyTorch fused AdamW. No change to model architecture or training rule relative to Stage26 candidate definitions.

Six independent seeds 2701–2706, 446,112 parameters, CPU FP32, batch 4, sequence 64, 280 shared pretraining steps per seed, 180 full adaptation steps (165 for short), 12 pilot steps (11 for short), independent randomized pilot/full orders. AMD EPYC 9V74, Python 3.13.5, PyTorch 2.10.0+cpu, G++ 14.2.0, three concurrent workers pinned to logical CPUs 0/1/2 (each single-threaded), two waves, uncontrolled clock; cache/frequency contention may affect timing. Stage25 C++ flags as registered, built once before workers. All six exit codes zero. The attempted streaming tool invocation was rejected before execution; no interrupted measurement or discarded seed in this stage. 54 pilot runs (642 steps), 54 full runs (9,630 steps), 1,680 pretraining steps, total 11,952 optimizer steps. Validation uses 3,072 predictions (seed27400), final test 6,144 (seed27401), separate corpus splits; corpus manifest identical to Stage26. These are new initializations and sampled windows, not a new domain or new corpus. Historical test outcomes explicitly used as development evidence; Stage27 test outcomes do not inform the selectors. Decisions persisted in pilot_*.json before any full measurements for that seed. No checkpoint binary saved.

Static selects from the Stage26 paired records with worst observed quality and storage constraints, optimizing median paired time. Adaptive selects using pilot validation NLL, worst of three saved-storage samples, and projected time. Full-validation oracle is a retrospective diagnostic; its search cost is not included, so its timing is not a deployable claim. Static online profiling cost is zero, not total historical research cost zero. Timings are paired medians and ranges, not confidence intervals. Storage is nonparameter backing storage saved for backward, not process/allocator peak or measured physical traffic.

## Results

Positive time reduction denotes faster; negative denotes slower. Feasible refers to realized test NLL and saved-storage constraints; separate validation feasibility is reported in summary.csv. Median within-seed deltas, not deltas of marginal medians.

| Profile (NLL limit, saved reduction) | Static selection | Static adaptation reduction | Static test feasible | Adaptive steady reduction | Adaptive net reduction incl. search | Adaptive test feasible |
|---|---|---:|---:|---:|---:|---:|
| tight (0.005,0%) | 001 | 5.01% | 6/6 | 11.28% | -76.13% | 1/6 |
| speed (0.05,0%) | short | 11.91% | 6/6 | 11.28% | -75.87% | 6/6 |
| balanced (0.05,6%) | 101 | 12.38% | 6/6 | 11.28% | -76.13% | 6/6 |
| memory (0.05,10%) | 110 | 7.52% | 6/6 | 9.99% | -79.49% | 6/6 |

Primary balanced adaptive: 101 selected four seeds, 111 two. Test constraints PASS 6/6, median steady time reduction 11.2789% PASS (range 1.1304–23.8424%; 6/6 faster), median time overhead relative to static 0% PASS; median single-shot net reduction -76.1317% FAIL (range -85.4424 to -58.7893%; 0/6 faster). Joint FAIL. Pretraining-inclusive net time reduction -27.216%. Median validation-oracle regret 2.497% on five full-validation-feasible seeds; one full-validation failure is reported separately (validation delta +0.052186, test delta +0.048450). All adaptive and static balanced test deltas <=0.05 on these seeds, but this is not a statistical noninferiority guarantee. Static 101 (the historical candidate, not selected using Stage27) achieved 12.3769% median reduction (1.1304–23.8424%, 6/6 faster), saved 6.677%, NLL delta median +0.011534, max +0.048450; including shared pretraining gives median 4.2746% total time reduction. Static tight 001 max NLL increase 1.45038e-5; 5/6 faster. Memory profile 110 saves 13.354%, 4/6 faster. Oracle balanced 13.6734% median reduction, 6/6 test-feasible, excludes exhaustive search overhead.

Search_ns includes copies, dry warmups, pilot training, validation and selection. Median search 3.155 s, 84.481% of ordinary adaptation. Hypothetical amortization at fixed identical measured workloads: balanced adaptive break-even repetitions [10,8,4,5,74,12], median 9, range 4–74. This is break-even against dense, not against the cheaper historical policy, and not observed repeated-workload performance. Median paired Spearman (midranks for ties) of projected pilot vs full time ranks +0.275; pilot vs full validation NLL ranks -0.706897. Six seeds only, not proof of universal anticorrelation; short-prefix validation was an unreliable proxy here. In tight profile pilot selected gated configurations for all six and failed final test constraints five times. Do not tune thresholds after observing these outcomes.

Exploratory matched-linear-MAC comparison: static 101 versus short (180 gated vs 165 dense, MAC budget difference ~0.063%, excluding sequence mixing/nonlinearities/optimizer): median time reduction 2.9191%, faster 4/6; paired median NLL delta -0.009108, better 5/6; saves retained storage. This secondary comparison is not a preregistered winner claim. Stage26 candidate 101 now has all 11 seeds faster than dense across two distinct timing schedules; do not pool as a controlled effect size or claim independent corpus/hardware replication.

## Audits and limitations

All frozen pilot decision files match recomputed selections and final records; all historical choices reproduced; 108 candidate rows, 72 policy rows, 6 rank rows, 10,272 per-update optimizer timings across pilot and full; all 6 full audit sets and exact update counters pass. Maximum active-gradient relative error 0, actual full/gated GEMM counts 6/4 for ordinary and selective autograd; skipped optimizer states unchanged; maximum relative L2 optimizer error against FP64 in stress audits 1.12983e-6. Same-gate R-only NLL exactly matches ordinary autograd on all six. Exploratory same-gate comparison across optimizer implementations: maximum absolute final NLL difference 0.011519 in gated seed2705 (streaming lower NLL than fused); exceeds earlier Stage26 0.005 tolerance, which is NOT a Stage27 preregistered criterion. Numerical local audits are not identical training trajectories or convergence guarantees. No GPU, actual FPGA, pretrained production-scale LLM, energy, peak RSS, or composite timing uncertainty measurement. Selection budgets, thresholds and parallel schedule chosen by investigator. New corpus/domain, larger models, independent hardware, and longer convergence remain necessary.

## Reproduction

From experiments/stage27 with Stage18/20/22/25/26 dependencies present, including Stage26 paired.csv:

```
sha256sum -c SHA256SUMS
python summarize.py
g++ -std=c++17 -O3 -mavx2 -mfma -fno-math-errno -ffp-contract=off -shared -fPIC ../stage25/stream.cpp -o ../stage25/stream.so
bash run_all.sh
```

Use permitted distinct logical CPUs (0/1/2 here); avoid oversubscribing CPU quota. Rerun overwrites raw seed records. Archive includes exact original measurements, pilot decisions, per-seed environment, logs, exits, summary tables and all Stage27 code. SHA256SUMS lists all payload files; measurements.tar.gz is not itself listed. `summarize.py` reads Stage26 paired.csv from adjacent stage26 directory. `checks.json` holds the primary decision. Next: profile-guided selection with a compact historical database and conservative feasibility margin; test the fixed 101 and 001 candidates on larger/pretrained models before further optimization, with an independent corpus and physical memory/throughput measurement.
