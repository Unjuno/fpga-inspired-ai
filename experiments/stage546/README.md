# Stage 546 — Restore the lead limit after sustained recovery

Source `../stage34/env.sh` in each directory. Run `python recover546.py` then `python ../stage548/report548.py` after Stage 548. Match Stage 540 at a hypothetical 100 MHz, seeds 99–114, ±4 ns timing noise and 192 cases per policy. Once reproduces the reset-armed Stage 540 threshold 16 controller.

After 16 consecutive cycles with neither ring head ready, relax the three-word limit. Wide permits a lead of 128, the entire finite stream. Tight permits seven. Restore three after 16 or 64 consecutive cycles with at least one ready head, including compute-busy cycles. Reset the counter on transition or interruption. The first cycle with the new policy counts toward the next interval.

Outstanding lead can exceed three at recovery. Block new requests from the leading writer until it catches the limit. A refused offer remains stable even when the cap tightens. Opened and closed count transitions, stalled counts closures with a refused offer carried across the edge, and exceptions counts accepted carried offers that exceed the restored budget. Peak measures absolute cumulative read lead.

| Policy | Mean µs | Closures | Stalled | Exceptions |
|---|---:|---:|---:|---:|
|Once|12.1380|0|0|0|
|Wide 16|12.1446|892|491|344|
|Wide 64|12.2159|531|252|125|
|Tight 16|12.2239|754|397|159|
|Tight 64|12.2882|534|227|98|

Wide 16 improves the 960 ns mean from 12.661 to 12.619 µs but regresses at 1280 ns from 14.737 to 14.811. None improves the overall mean.
