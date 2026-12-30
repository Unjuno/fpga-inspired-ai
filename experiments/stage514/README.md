# Stage 514 — Mapped replay of flow ownership and interleaving

Run `python mapped514.py` with the Stage 502 primitive models. Test head 116 on tail seed 44, two window sizes and first, rotate and sticky. Compare external requests, addresses, tickets, completion cycles, job tags and signed sums after mapping. The internal pop is excluded. All six runs passed and each netlist contains two RAM primitives. At sixteen words sticky changes 36 of 64 global completion positions. Per-flow order remains intact. The simulation uses zero-delay cells.
