# Stage 522 — Test bounded arbitration on held-out delay seeds

Run `python credit522.py` with Stage 517 tools. A biased up/down counter starts at the limit, increments for accepted port 0 words and decrements for port 1. Each endpoint suppresses only the writer that would cross it. Refused offers retain ownership. Both streams have 128 words. All 192 head 116 RTL traces passed at depth 16 with seeds 83–98, disjoint from Stage 521.

| Policy | Even cycles | Late on 0 | Late on 1 | Paired wins over strict |
|---|---:|---:|---:|---:|
|Strict|1074.5|1063.5|1067.5|0/48|
|Unlimited|1056|1118.5|1125|17/48|
|3|1062.5|1059.5|1056.5|41/48|
|6|1058|1066.5|1061.5|25/48|

Cycle entries are marginal medians. Limit six on late port 1 has a lower median than strict but wins only six paired trials out of sixteen. Limit three recovers batch performance under skew at some cost to the fast stream. With all late reads on port 0, the median maximum port 1 gap rises from 32 cycles under unlimited bypass to 45.
