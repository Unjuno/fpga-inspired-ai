# Stage 504 — RTL oldest-ready selection with tagged completion

Use Stage 498 dependencies. From each stage directory source `../stage34/env.sh`. Run `python verify504.py`. The slot index and term number form the memory ticket. At dispatch record which other slots are older. Clear references to each released slot before reuse. Select the oldest eligible group using these masks and hold its slot through term three. The output carries the original tag and may be out of order.

Replay all four policies, two depths and four memory profiles at seed 41 on heads 116–118. All 96 tests passed cycle checks for requests, tickets, engine consumption and result tags, plus all four native sums on 6,144 jobs including repeated inputs. The two producers stay saturated, and the output accepts every result. The testbench uses the model's raw completion events. It does not implement the ordered sink until Stage 506. As in Stage 497, reset requires outstanding memory transactions to be flushed.
