# Stage 144 — Optimize marginal table cost

Run `python joint.py` here. Initialize from Stage 142 lut or share.
Visit each row in order. Treat a table already used elsewhere as free
and solve the remaining four-group partition exactly by subset dynamic
programming. Accept only strict reductions in total unique-table cost.
Cache final plans in plans.json for routing. The first pass can skip
an independently optimal row if no reusable candidate exists.

| Rows | Lut start → final cost (reuse) | Share start → final cost (reuse) |
|---|---:|---:|
|4|37 → 35 (1)|48 → 35 (1)|
|8|67 → 65 (1)|83 → 69 (5)|
|16|126 → 124 (1)|172 → 122 (6)|

Each case stabilized on the second pass. The solutions depend on the
initial grouping. A reduction requiring simultaneous changes to multiple
rows can be missed. Cost excludes adders, packing and fanout.
