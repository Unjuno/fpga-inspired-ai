# Stage 551 — Swap latency regimes halfway through each stream

Source `../stage34/env.sh` in each directory. Run `python phase551.py` and after Stage 553 run `python ../stage553/report553.py`. Use Stage 546 controllers at hypothetical 100 MHz, with 32 seeds 139–170. Each half has 16 jobs per stream and eight late reads. B and F alternate late reads across streams at 1280 and 320 ns respectively. S and T put 640 ns reads on stream 0 and 1 respectively. Other reads take 30 ns. Use Stage 534 style ±4 ns noise. Reuse the same eight local offsets, noise and refusal draws across halves. Reversing a pair preserves the exact delay and refusal histogram.

The boundary is per-stream word index 64. Mid0 and mid1 are the zero-based cycles when each stream issues that accepted read. They can differ. Late counts restorations from the later boundary onward. This models a change in address regions. A simultaneous external time change could behave differently.

| Policy | Mean µs | Wins / losses vs once |
|---|---:|---:|
|Once|11.6871|—|
|Wide 16|12.0273|21 / 179|
|Wide 64|11.9228|32 / 151|
|Tight 16|12.1760|11 / 192|
|Tight 64|12.1079|15 / 188|
|Fixed three|12.4286|8 / 195|
|Unrestricted bypass|11.5910|165 / 80|
|One-way three to seven|12.0045|17 / 170|

Each row covers 256 paired cases. Ties are omitted. Bypass has the lowest overall mean, though once leads it on SB and TB. Wide 64 beats once on TS by 0.012 µs in the group means and trails it on the other seven orderings. These are descriptive differences on paired synthetic inputs.
