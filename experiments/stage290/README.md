# 290 — Price packed sign traffic on newer text

Run `python traffic.py && python summary.py` here after Stages 287–289.
Use Stage 286's serial model, replacing 97 clocks per sign transaction
with the packed selector's width/8 + 1. Each rollout has 31 queries
and one insertion per full scan including the initial load. The first
bound overlaps projection loading. Charge the same interface cost at
equal widths, assuming signs arrive packed. The RTL test used stride
channels. No routing cost for irregular feature gathering is included.

|Selection|Newer reference savings|Newer greedy|Newer Full3|
|---|---:|---:|---:|
|Stride 8|40.12%|78.33%|28.33%|
|Free 8|42.68%|76.24%|26.44%|
|Random 16|44.31%|78.79%|28.71%|
|Stride 24|44.18%|79.04%|29.05%|
|Stride 32|43.23%|78.63%|29.01%|
|Random 32|45.07%|79.23%|29.26%|
|Local 32|44.52%|79.28%|29.31%|
|All 96|45.08%|79.21%|29.08%|

The fixed random 32-bit map comes within 0.01 percentage points of
all 96 on newer reference text. Local 32 is marginally ahead on both
generation tasks. These are exploratory comparisons on 324 newer
windows across three heads. Differences this small cannot establish
a general winner. Cost covers scoring and serialized tag operations,
excluding upstream features, packing and other system costs.
