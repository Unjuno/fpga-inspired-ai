# Stage 535 — Release credits after consecutive missing heads

Source `../stage34/env.sh` in each stage directory. Run `python sweep535.py`. Begin with the Stage 525 both design, which defers reuse, computes request valid in parallel and limits accepted read lead to three. Count consecutive cycles with neither ring head filled, including startup and cycles when compute is busy. A filled head clears the count. After N misses, permanently allow unrestricted bypass until batch reset. No future delays enter the decision. A stalled request retains its writer. This proxy cannot distinguish a slow response from a queue that has yet to issue.

Replay Stage 532 at 100 MHz with seeds 83–98. Mean µs across 192 equally weighted trials per policy follow.

| Threshold | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
|Mean|12.259|12.226|12.234|12.248|12.235|12.276|12.364|

Strict, bypass and fixed three average 12.588, 12.288 and 12.401 µs. At threshold 16 the release counts are 4, 27, 48 and 48 out of 48 as long delay rises from 320 through 1280 ns. The released column records the first unrestricted cycle, zero for no transition. Peak is the maximum absolute accepted word lead.
