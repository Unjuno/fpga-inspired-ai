# Stage 501 — Store one tag per four tickets

Run `python tags501.py`. For depths 4, 8 and 16 the low two read-pointer bits recover the beat position. Store the ten-bit job ID only on accepting beat three, indexed by the upper write-pointer bits. This allows earlier slots to wrap while the previous job still owns its final slot. All groups must contain exactly four beats and counters start aligned. Simulate head 116 for seed 41, both random profiles, return periods one and four, and all three priorities. All 36 checks passed. Route as in Stage 499.

| Slots | Full cells / RAM | Compact cells / RAM | Compact median MHz |
|---|---|---|---:|
|4|902 / 0|838 / 0|103.10|
|8|754 / 3|756 / 2|103.33|
|16|794 / 3|840 / 2|101.93|

At depth four compact storage saves 64 cells. At sixteen it trades 46 additional cells for one fewer RAM block. Reduced metadata width alone does not predict mapped logic area.
