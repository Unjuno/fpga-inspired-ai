# Stage 163 — Buffer overlapping output waves

Run `source ../stage34/env.sh && python window.py`. Give each Stage 162
bank its own issue time. Wave i starts in a bank after that bank finishes
i−1 and after all banks retire i−depth. Retire at the latest completion.
Reconstruct every requested ID by multicast and check the original tile.
The event model assumes instant retirement and no downstream stalls.

| Greedy width, one port | Depth 1 | 2 | 4 | 8 | Independent |
|---|---:|---:|---:|---:|---:|
|8|1190|896|858|854|854|
|16|733|604|585|567|567|
|32|451|364|351|351|351|

At width 32, four slots reach the independent read bound but storing
all uncompressed 15-bit results costs 46,080 bits. Buffer estimates
exclude tags, control, additional ports and output accumulation.
