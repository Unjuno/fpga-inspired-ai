# Stage 543 — Recheck startup guards at placement clocks

Run `python routes543.py` then `python report543.py 541 542 543`. Fresh seeds 115–122 with the Stage 541 workload, four long delays, three original skew labels and six placement frequencies per design from Stages 536 and 542. Mean estimated µs over 576 batches per cell follow. Each placement samples the deadlines at its own frequency.

| Mode | Ordinary | Two slow heads |
|---|---:|---:|
|Reset 8|11.5215|11.8021|
|Response 8|11.6722|11.9884|
|Pop 8|11.7669|12.0864|
|Reset 16|11.6473|12.0094|
|Response 16|11.5212|11.8418|
|Pop 16|11.5719|11.9146|

The pop guard eliminates all pre-compute releases. All response guards release early under stress. Reset 8 is fastest under stress despite its early transitions. The ordinary leaders differ by under one nanosecond on average. Stage 541 and this table differ in both seeds and clocks. Six placement samples and synthetic delays cannot establish a board-level winner.
