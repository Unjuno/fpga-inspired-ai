# Stage 409 — Looking past busy history contexts

Run `python window409.py` here. Model one issue and one completion port.
At each cycle, issue the earliest available context in the first D pending
jobs. Retire the oldest due completion by due time then input index. A
context becomes reusable next cycle. Drain all responses. Verify each
choice and probe against Stage 406 at 14 bits and 16 µs per count.

Use both 96-job paths with 16 synthetic delay seeds (3–13 cycles).
Phase retains original input order. Mixed randomly interleaves contexts
while preserving each context's history and each job's delay. All jobs
are available from cycle zero. This models independent metadata streams.
It does not permit real CPU work to cross unavailable affinity phases.

| Lookahead D | Phase median cycles | Mixed median cycles |
|---:|---:|---:|
| 1 | 457.5 | 353 |
| 2 | 403.5 | 276 |
| 4 | 352.5 | 220.5 |
| 8 | 272 | 189.5 |
| 16 | 205 | 176 |
| 32 | 171 | 173.5 |
| 96 | 170 | 173.5 |

At depth 32 the phase median was one cycle above full search. The model
charges no delay for finding a ready job or compacting the queue. Area,
clock loss and completion reordering costs require a hardware experiment.
