# Stage 348 — Paired rollout timing by output tile

Time the same 16 prompts with head 116 under teacher forcing, greedy feedback and generated trigram blocking. Rotate six paths over six repetitions after warmup. Width zero is the original Torch cached backbone. All use Stage 345 dense scoring with Torch input projection and the native integer head. Include prefill, 31 decode steps and feedback. Exclude model construction, cache allocation, compilation and packing. CPU is Xeon Platinum 8573C with one Torch thread and g++ 14.2.0 using native ISA.

Width | Median ms per 32 predictions | Median paired speedup vs Torch
--- | --- | ---
Torch | 18.663 | 1.000
1 | 7.525 | 2.442
8 | 10.311 | 1.796
16 | 11.104 | 1.684
32 | 4.846 | 3.742
96 | 4.780 | 3.856

All predicted IDs match. Widths 8 and 16 regress against scalar rows. Width 96 narrowly leads 32 and is carried forward. The comparison to Torch includes dispatch and kernel differences as well as weight layout. Timing varies with host load.

```bash
source ../stage34/env.sh
python bench348.py
python report.py
```
