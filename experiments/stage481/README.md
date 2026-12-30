# Stage 481 — Hardware FIFO for the folded head

Use Stage 477 tools. In each stage directory source `../stage34/env.sh`. Run `python queue481.py`. Put a fall-through FIFO in front of the folded engine. Each entry stores data and first/last markers. Empty queues bypass directly when the engine is ready. Full queues can accept a replacement while popping. Compare shifting stored words on pop with circular read and write pointers. Reset clears occupancy. The output sink must accept every valid result.

Repeat Stage 480 on head 116 with 3,072 words per case. A blocked source holds its word and freezes its phase. The Icarus bench checks ready and occupancy each cycle, the coded bus after each engine input, result timing and all signed sums. Both architectures match all 15 software queue cases in peak occupancy, stalls and completion cycles. Eight-word bursts need four entries with two multipliers and six with one for zero stalls at this pacing.
