# Stage 520 — Check independent writers after iCE40 mapping

Run `python mapped520.py` with Stage 502 simulation models. All eight replays pass on head 116, tail seed 44. Each uses two RAM primitives. At eight words, skipping changes 38 global completion positions versus 20 under strict arbitration. At sixteen words each changes 36. The replay checks requests, addresses, tickets, tagged results and signed sums against the expected cycle trace. Internal pops and physical timing are outside this zero-delay check.
