# Stage 493 — Late arrivals and immutable preselection

Run `python compare493.py` with Icarus. Replay Stage 487's four workloads and four seeds with one reserved slot per producer. Model a locked choice by retaining the first eligible flow until issue. Compare grants, issue timing and every descriptor ID against the corresponding model in RTL. Count tag differences versus ordinary round robin once per issue position. The changed column repeats the trace count on both flow rows.

| Pattern | Locked tag differences out of 1536 | Revised flow 1 p95 | Locked flow 1 p95 |
|---|---:|---:|---:|
| Balanced |4|93.5|93.5|
| Skew |170|42.25|53|
| Rotate |76|185.75|185.75|
| Probe |178|15.5|30.75|

Direct and revise match the original order in all 6,144 jobs each. Lock changes 428 issue positions with identical service cycles. Values are means of four per-seed release-to-issue p95s in cycles. Commitment before the other producer arrives can delay a probe even when that producer would have had priority at issue.
