# Stage 484 — Stress inferred prefetch RAM at gate level

Run `python gates484.py` with Stage 465 simulation tools. Synthesize both Stage 483 wrappers and folded cores for head 116. Replay two native positions (768 words) through the iCE40 primitive models. Sixteen consecutive offers every 64 producer cycles overload these shallow queues. Check externally visible ready, coded bus, result valid and sums. Reconstruct peak occupancy in the bench since internal count may be optimized away.

Both framing choices match the independent Stage 480 model. Two multipliers incur 336 blocked cycles and finish in 3,374 cycles. One incurs 1,008 and finishes in 4,064. This exercises simultaneous replacement and repeated RAM address wrap. No post-route delays are simulated.
