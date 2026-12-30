# Stage 452 — Self-inverse XOR codes with unchanged references

Run `python star452.py` with Stage 450 setup and splits. Enumerate every subset of unchanged reference bits per field. Each remaining output keeps its own bit and XORs in zero or more references, up to the total fan-in limit. Pick the cheapest reference mask per output by calibration transitions, breaking ties by mask value. Choose the best subset by total changes, then total inputs and mask list. Applying the map twice cancels all reference contributions. Check every code and all replayed words.

| Maximum inputs | Changes | Reduction from binary |
|---|---:|---:|
|2|1989638|15.118%|
|3|1986252|15.263%|
|4|1985731|15.285%|

These 32-wire codes all lose to Stage 450 XOR2 (1,956,512 changes). Increasing the fan-in from three to four saves just 521 changes over six traces.
