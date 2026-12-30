# Stage 375 — Bank rotation for paged KV reads

Run `python banks375.py` here. Replay Stage 374 growth at budgets 128 and
256 with 4, 8 and 16 slots per page. For every advancing lane, scan the
entire live suffix including the new entry. Synchronize lanes at each logical
index. Service time is the maximum queue length over single-port banks for
that index. Ideal assumes unlimited banks. One read represents one abstract
KV stripe. Prefix access, writes, arithmetic and physical timing are excluded.

For physical slot a and B banks, retain row floor(a/B). Linear uses a mod B.
XOR folds the row into the low bank bits. Lane rotates by the lane number
within each aligned group of min(page size, B) slots. The smaller group keeps
different owners disjoint when a page covers only half a row. Lane ownership
is stable for the lifetime of a request.

| Banks | Ideal cycles | Linear | XOR | Lane |
|---:|---:|---:|---:|---:|
| 4 | 547601 | 2197938 | 1625339 | 818182 |
| 8 | 547601 | 1984174 | 861451 | 619301 |

Totals pool all 144 traces per cell. Consecutive page frames can map the
same offset to the same bank. Rotation reduces these conflicts substantially.
