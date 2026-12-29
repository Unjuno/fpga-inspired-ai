# Stage 162 — Broadcast identical requests

Run `source ../stage34/env.sh && python broadcast.py`. Partition output
IDs into waves of a fixed width. For each of 24 independent groups,
broadcast a table read to all lanes requesting that ID in the wave.
Greedy starts with the first unused output then maximizes matches to
the wave's per-group ID sets. Lex sorts the 24 IDs lexicographically.
All schedules are static for head116.bin.

| Width | Original distinct / cycles | Greedy distinct / cycles | Lex distinct / cycles |
|---|---:|---:|---:|
|4|38264 / 2035|26023 / 1733|31267 / 2009|
|8|29838 / 1658|17995 / 1190|22341 / 1444|
|16|21183 / 1137|11570 / 733|14617 / 925|
|32|13940 / 728|7157 / 451|8994 / 544|

One port per group, 49,152 logical requests. Lockstep waits for the
slowest group per wave. Independent takes the maximum over total group
service times. Lower bound assumes perfectly balanced pooled ports.
These modeled read cycles exclude broadcast and permutation networks,
table generation, assignment fetch and reduction. The 24 parallel
groups are separate from Stage 165's single serial reader.
