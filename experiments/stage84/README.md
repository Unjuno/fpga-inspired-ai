# Stage 84 — asymmetric KV bit allocation

Run `source ../stage34/env.sh && python mixed.py` as in Stage 81.
Fix total key plus value code bits per channel and sweep integer splits
with 3–9 bits each. Peak calibration and all three domains are unchanged.
Equal channel counts make ideal bytes per token across the three blocks
18 times the budget. Static scales, alignment and traffic are excluded.

| Budget | Bytes/token | Equal split max KL | Lowest observed K/V | Its max KL |
|---:|---:|---:|---|---:|
|8|144|.00065197|4/4|.00065197|
|10|180|.00012257|5/5|.00012257|
|12|216|.000030031|7/5|.000022881|
|14|252|.000007300|8/6|.000007037|
|16|288|.000002325|9/7|.000001932|

Stage 81's higher sensitivity to key quantization did not always justify
moving one bit from values to keys. At budget 12 that change lowers
maximum KL by 23.8% on these three domains. This is selection on observed
results. Stage 85 evaluates the same pair on later repository documents.
