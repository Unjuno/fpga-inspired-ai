# Stage 568 — Time prediction from token IDs through probability output

Source `../stage34/env.sh` in each Stage 568–573 directory. Run `python full568.py` with the Stage 564 and 565 tables. Refit Stage 562 experts at seed 201. Use the five-weight count selector (564 policy 2) and the 8/16 override (565 policy 8). Each compares all-row neural inference against skipping rows with count weight 16. Compare full and sparse within a policy. The override sacrifices NLL for higher skip rates.

Include suffix dictionary queries, interpolation, confidence and gate computation, table lookup, neural evaluation, mixing, row gathering and output assembly. Use only four input IDs per example. Exclude model fitting, loading, tokenization, slicing the input batches, scoring and comparisons. One CPU thread, Xeon Platinum 8573C, batch 256 with a partial tail. Warm both paths on the first batch and alternate order by batch and repeat. Sum batch times in ns per pass. Report median of two paired full/sparse ratios. Lookup0 and lookup1 include gate work. Mix0 and mix1 include the neural path and output assembly.

| Policy | 329 ratio | 364 ratio | Full lookup share 329 / 364 |
|---|---:|---:|---:|
|Five weights|1.079×|1.065×|61.3% / 63.5%|
|8/16 override|1.345×|1.378×|60.4% / 61.7%|

Including the dictionary limits the benefit compared with the narrower Stage 567 benchmark. All paired probabilities agree exactly in these runs. The two repeats on a shared CPU give exploratory timing only. No autoregressive generation, serving overhead or FPGA timing is measured.
