# Stage 42 — bounded sparse issue

Run `source ../stage34/env.sh && python bounded.py` in the Stage 40
environment. Same four cyclic banks and exact global masks as Stage 41.
Each cycle prioritize columns with more pending consumers, ties by address,
then select low rows first. Skip busy banks and rows. One accumulator
write per row, one address per bank, bounded total MACs and bounded
consumers per read. Verify exact coverage without duplicated products.
Lower bound per tile is the maximum of row demand, total work divided
by MACs rounded up, and busiest bank after ideal bounded broadcast.
864 per-layer records including 8 and 32 row windows.

| MACs | Broadcast limit | Cycles | Lower bound | Reads |
|---:|---:|---:|---:|---:|
|4|1|8668|8668|31104|
|4|2|7972|7776|17958|
|4|4|7973|7776|12067|
|8|8|4427|3888|10654|
|16|4|3369|2909|12610|
|16|8|3242|2090|11115|

Above at 1/8 retention and 32 rows. Four MACs saturate quickly. Relaxing
fanout from two to four slightly worsens this greedy schedule despite fewer
reads. With 16 MACs and fanout eight the schedule takes 68.6% more cycles
than the unlimited Stage 41 read model (1923). This gap includes heuristic
inefficiency. Assumes arbitrary queue access and one-cycle accumulation.
Scheduling logic, pipeline latency and physical clock remain unmodeled.
