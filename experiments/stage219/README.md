# Stage 219 — Skip the head on a cache hit

Run `source ../stage34/env.sh && python skip.py` with Stage 217 tools.
The Stage 216 cache gets the start pulse and the last observed target.
After three clocks a hit completes the transaction. A miss launches
the Stage 217 base head. Supply the first four-byte activation word
on the fourth clock of a miss and hold each word for 16 clocks as
before. The first query of each window must miss, allowing the clear
to overlap scoring. A miss takes 3,339 clocks.

The first windows of the first three Stage 124 documents gave 35 hits
and 66 correct predictions in 285 positions at seed 117. Check the
launch signal, completion and winner on every transaction. These scans
cost 834,855 clocks instead of 950,760 for always computing the head.
Three unconstrained HX8K routes used 1,837 LCs and 17 RAM blocks at
median 67.04 MHz. The hit avoids issuing a head evaluation. This is
not a measurement of energy or a clock-gated implementation. External
features, pin timing and board execution are outside the estimate.
