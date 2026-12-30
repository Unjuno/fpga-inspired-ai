# Stage 489 — Route two-flow quota and arbitration logic

In each stage directory from here source `../stage34/env.sh` with Stage 464 routing dependencies. Run `python route489.py`. Route standalone dispatch on HX8K CT256 with seeds 1–3, automatic pins and 50 MHz target. The fixed comparator uses quotas on the same compacting array.

| R | Service | Cells | Median internal MHz |
|---|---|---:|---:|
|4|Round robin|257|88.64|
|0|Round robin|238|89.37|
|1|Round robin|242|89.37|
|1|Longest|242|81.93|
|1|Capped|249|80.28|
|1|Oldest|260|88.98|

Reserving one slot per flow costs four cells over full sharing with round robin. Capping the streak adds control state. Timing here excludes the consuming arithmetic and external descriptor interface constraints.
