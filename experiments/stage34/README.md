# Stage 34 — exhaustive memory-resource estimation and research reset

Archive verified locally: stage34_verified.zip, 1246 entries, ZIP CRC check passed, SHA-256 217a004c00e5ee70f30c41ce362447d3c8578b1636e13a003a5294372dc42459, Git blob 4d526214747abd19f3f7425044474bfcc7118e65. This commit records the results and limitations; the archive itself has not yet been transferred.

924 valid grid trials (six shapes, all integer microbatches, three execution routes, four seeds) and 231 fresh-seed confirmation trials, 12 updates each. CPU AMD EPYC 9V74, PyTorch 2.16.0+cpu, Python 3.12.16, FP32, fused AdamW, one thread per worker, concurrent workers, uncontrolled clock. Reported prior audit: saved-storage exact match for 720 historical + 3300 grid + 825 confirmation records. Maximum relative initial gradient difference 5.26e-7; test NLL absolute difference 2.98e-7. Final weight and optimizer state comparisons limited to initial 168 trials. No GPU, physical FPGA, energy or long-run guarantee.

## Corrections
568 initial runs executed the wrong route and were excluded and rerun. Old invalid route logs were also inadvertently included as duplicate measurements in the frozen predictor; removed in the corrected analysis, affecting B c6,c7,c14,c15,s7. No changes to maximum8 selections across 126 decisions. Earlier claim of 3 MiB duplicate variation withdrawn. Corrected analysis uses the same confirmation seed, not another independent run.

## Findings
16 of 693 held-out candidate predictions exceeded a 16 MiB underprediction margin, all shape B (width144, batch16, sequence192). Maximum 24.87 MiB. 736/924 runs reached a higher peak after update 4. New-seed median absolute error 2.039 -> 0.684 MiB and maximum underprediction 24.283 -> 2.914 MiB using same-candidate history. This uses more calibration information. No hard memory guarantee.

| Policy | Success | Cap breach | Missed feasible | Median regret |
|---|---:|---:|---:|---:|
| old16 |82|0|24|19.45%|
| maximum8 |93|0|13|16.94%|
| old8 |96|0|10|22.15%|
| maximum16 |81|0|25|22.01%|
| median4 |99|0|7|16.94%|

126 overlapping cap decisions, 20 infeasible. Equal-margin comparison does not establish superiority. Leave-one-seed-out maximum+8 MiB exceeded by 4/924 candidate observations. Treat as empirical selection, not safety guarantee.

## Next direction
Freeze fine-grained RSS prediction as a supporting component. Return to FPGA/EDA-inspired computation structure: lifetime scheduling, operator ordering, layer-specific rematerialization, planned buffer reuse, matched-budget comparison with standard microbatching/checkpointing, longer training, GPU and actual FPGA validation. Preserve negative results. Stage 35 is planned, not measured.

## Archive status
The original ZIP is available in the user's Library as stage34_verified.zip. This report is a transcription of the previous research audit, not a fresh rerun. Full source, inputs and raw measurements still require transfer. Stage 33 original (distinct from 33R) and Stage 17 original remain unresolved; do not treat missing artifacts as reproduced.

## Restoration update (2026-12-29)

The exact original ZIP and all 1,246 original entries are now mirrored in this directory. The archive SHA-256 and all 1,245 payload checksums match. See [restoration audit](../../RESTORATION_STATUS_20261229.md) for the status of earlier stages. The previous paragraph records the earlier transfer status.
