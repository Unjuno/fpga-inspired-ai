# Stage 519 — Concentrate slow words in one writer

Run `python skew519.py`. Repeat Stage 515's sixteen late words at depth 16 with head 116 RTL and seeds 51–58. All 96 replays passed. Entries show median total cycles and median maximum inter-result gaps for streams 0 and 1. Gaps exclude startup and time after each stream finishes.

| Late words | Strict | Bypass | Round | Empty |
|---|---|---|---|---|
|8 each|1084.5 / 83 / 83|1046 / 62 / 52|1051 / 59.5 / 54|1048 / 62 / 52|
|16 on 0|1057 / 52 / 52|1117.5 / 52 / 32|1124 / 52 / 32|1121 / 52 / 32|
|16 on 1|1070.5 / 51 / 51|1122.5 / 32 / 51|1112.5 / 32 / 51|1117.5 / 32 / 51|

All three skipping policies reduce the unaffected stream's maximum gap under concentrated delays, yet extend batch time. Test a bound on inter-stream progress before choosing a default.
