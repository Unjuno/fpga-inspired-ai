# Stage 437 — Choosing a kernel before observing any generated token

Run `python dispatch437.py` followed by `python report.py` here using
Stage 435 dependencies. Select original only when stops are disabled and
each group has identical caps internally. These complete groups have
no idle incremental steps. Select exact otherwise. Use Stage 352 blocks
4–7, head 116 and all six Stage 393 profiles. These blocks were outside
the initial compaction tests. The rule uses only declared metadata.

Each group shape has 72 pairs across three rotations, including Python
selection, prefill and decode. Median elapsed ratios versus original and
counts of faster trials follow. Traced warmup checks repeat on timed rows.
All hidden comparisons and 432 timed outputs matched.

| Schedule | Always exact | Faster | Switch | Faster |
|---|---:|---:|---:|---:|
| Queue 2, width 8 | 0.966 | 43/72 | 0.911 | 50/72 |
| Stripe 4, width 16 | 0.951 | 45/72 | 0.960 | 51/72 |

On width eight short inputs the switch selected original yet measured
0.929× original in a separate call. These same-kernel controls show
substantial timing variation. The results do not establish that the
switch consistently beats always compacting.
