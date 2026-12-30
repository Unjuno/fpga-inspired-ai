# Stage 483 — Synchronous RAM prefetch and implicit framing

Run `python bram483.py` with Stage 482 tools and workload. Keep one front word and prefetch from a 256-address synchronous RAM tail on pop. A direct fill handles empty or last-word replacement. Logical occupancy is capped at the configured depth. Read and write pointers wrap independently. The stored variant carries both markers. Implicit stores only 32 data bits and reconstructs first/last from a modulo-four counter advanced on engine acceptance. It requires fixed four-word groups starting at reset and cannot carry arbitrary markers.

| Multipliers | Framing | Median cells | RAMs | Median MHz |
|---|---|---:|---:|---:|
|2|Stored|738|3|136.13|
|2|Implicit|729|2|129.58|
|1|Stored|590|3|134.30|
|1|Implicit|582|2|140.39|

Implicit framing removes one RAM in both widths. The explicit prefetch wrapper costs more logic than automatic inference for the deeper ring in Stage 482. At small depths much of the available memory goes unused. Stage 485 tests growing the logical capacity.
