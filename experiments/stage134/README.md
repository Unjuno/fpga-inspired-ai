# Stage 134 — Distributed arithmetic for frozen projections

Run `python distributed.py` here with Stage 120 tools. Use Stage 59's
two signed 16-term weight prefixes. Present one 16-bit input plane
per cycle, most significant first, asserting first on the sign plane.
Group g bits into a table of 2^g subset sums. Group one is the gated
constant adder tree control. Combine partial sums and initialize the
accumulator with the negative sign-plane sum. Each following plane
doubles the accumulator and adds the new sum. Pipe 1 registers the
partial sum before accumulation. Sample 8 + pipe clocks after the first
input edge. Issue a new vector every eight clocks without gaps.

Check 277 consecutive signed byte vectors per RTL design against Python
dot products. Route logic-only on HX8K with Stage 59 settings, three seeds.
Entries show LC / median estimated MHz. No serializer or memory included.

| Group | Pack | Pack piped | Down | Down piped |
|---|---:|---:|---:|---:|
|1|109 / 96.9|120 / 138.7|97 / 98.8|108 / 135.2|
|2|109 / 101.0|119 / 141.4|92 / 104.6|102 / 144.0|
|4|85 / 125.2|89 / 194.1|78 / 125.2|86 / 161.6|
|8|133 / 162.9|144 / 195.2|78 / 162.7|81 / 196.5|

Four-input tables improve both metrics over group one on both examples.
Group eight is expensive for pack but competitive for the sparser down
row. Two weight prefixes cannot establish a general optimum.
