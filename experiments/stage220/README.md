# Stage 220 — Associativity, replacement and longest-match fallback

Run `source ../stage34/env.sh && python ways.py && python report_ways.py`.
Every configuration has 256 logical entries total. Layout 3x128-2x128
means two independent 128-entry tables, keyed by three and two previous
targets. Look up every eligible tier, prefer the longest match, and
record the observed target in every eligible tier. Follow Stage 215
window resets and teacher forcing. Each set uses the Stage 215 address
modulo entries per tier divided by ways. FIFO preserves insertion order
on an update. LRU refreshes the entry. Costs in bits vary with tag
width, replacement state and physical RAM layout.

| Layout | Ways | Policy | Matches | New hits | Lost | Net |
|---|---:|---|---:|---:|---:|---:|
|2x256|1|FIFO|93279|15203|4819|10384|
|2x256|4|FIFO|96570|16295|5057|11238|
|2x128-1x128|4|FIFO|222828|25476|16694|8782|
|3x128-2x128|1|FIFO|90717|16167|4360|11807|
|3x128-2x128|2|FIFO|94347|16844|3538|13306|
|3x128-2x128|2|LRU|94440|16946|3781|13165|
|3x128-2x128|4|FIFO|95796|17330|4521|12809|

The two-way FIFO pair led this 25-configuration sweep with 30,731
correct of 90,915 on Stage 124 and 83,123 of 260,775 on Stage 112.
Counts pool three seeds on the same data. One-token fallback increases
matches but also displaces more correct base predictions. Repeated use
of these datasets makes these exploratory comparisons.
