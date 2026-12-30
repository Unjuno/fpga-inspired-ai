# 267 — Count unsuccessful certificate attempts

Run `python budget.py` after Stages 264 and 265. Use Stage 180's
program layout with 128 prefixes, seven words each, plus 2,048 suffixes.
Charge 2,944 words for each full scan. Every position after the first
in each window attempts certification, including failures. Charge
eight words per rescored candidate. The prefix bound also reads seven
words for each prefix. The independent bound tracks maxima during
projection loading. Assume a dedicated delta path, no sharing of
candidate work with full scans and no new program reads for maxima.

|K|Independent word savings|Prefix word savings|
|---|---:|---:|
|1|13.11%|−13.19%|
|2|15.18%|−8.93%|
|4|17.80%|−4.72%|
|8|20.58%|−0.21%|
|16|25.98%|4.67%|
|32|29.01%|6.23%|

The tighter bound skips more scans but consumes more program words
at every K tested. This is a schedule estimate. It omits top-K
maintenance, candidate address generation, projection load, storage,
control and pipeline drain costs. No throughput or energy claim.
