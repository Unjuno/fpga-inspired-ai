# Stage 415 — Distributed circular FIFOs with round-robin issue

Run `python banks415.py` here using Stage 410's Python and Icarus
environment. Replace the compacting window with six independent circular
queues of depth 1, 2, 4 or 8. Each stores seven-bit IDs. Context is implicit
in the bank. Issue one eligible head starting at the round-robin pointer,
then rotate past the winner. A full bank accepts a replacement on a pop.
A busy context waits until the cycle after completion. The single input
source holds a blocked item even when other banks have space.

All 256 Stage 410 trace/depth cases passed cycle checks for ready, issue
and picked descriptor. Each case drains 96 jobs. Depth denotes slots per
bank. Occupancy is measured after each issue and admission. Stranded counts
input stalls with at least one free slot after issue. Unused slot cycles
sum free slots during input stalls.

| Depth | Phase cycles | Mixed cycles | Phase stalls | Mixed stalls |
|---|---:|---:|---:|---:|
| 1 | 393 | 260.5 | 279.5 | 145.5 |
| 2 | 346 | 214.5 | 225 | 94.5 |
| 4 | 256.5 | 186 | 119 | 44 |
| 8 | 193 | 178 | 23.5 | 0 |

Medians use 32 traces per order. Of 30,365 stalled input cycles, 30,363
had space elsewhere. A free slot alone does not guarantee a ready job.
Stage 416 controls for total capacity and arbitration.
