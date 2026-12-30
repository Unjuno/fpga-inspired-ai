# 248 — Projected scan cost on greedy histories

Replay each direct map and require all window metrics to equal Stage
245. Count a full scan for a miss or two counts of one, a pair scan
for remaining pairs and no scan for singletons. Score every query in
software to preserve diagnostics. Each policy generates its own suffix.

For each of 1,929 rollouts budget two clocks for each of 63 included
prompt IDs and 31 fed-back IDs. The last output needs no further lookup.
Add Stage 238's 3,336 clocks per full scan and 408 per pair. Serial clear
adds one table depth per rollout. Baseline is 205,924,608 clocks for
61,728 full scans.

|Map|Full|Pair|Single|Mask clocks|Serial clocks|Serial saving|
|---|---:|---:|---:|---:|---:|---:|
|add|39569|5265|16894|134512956|134636412|34.62%|
|5|42179|6281|13268|143634444|143696172|30.22%|
|6|37306|9671|14751|128761236|128884692|37.41%|
|7|34380|10180|17168|119207772|119454684|41.99%|
|8|32049|11958|17721|112156980|112650804|45.30%|

The widest fold minimizes projected cycles but trails add by 108
position matches. These estimates exclude transformer features,
quantization, I/O and integration overhead. No wall-time or board test.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python costs.py "$s"; done
python costs.py
python summary.py
```
