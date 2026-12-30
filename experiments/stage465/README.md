# Stage 465 — Replay replicated iCE40 primitives

Run `python gates465.py` with Stage 464 tools, Icarus and vvp. Recreate the placement 1 partitions. Rename copy instances for Yosys JSON import to avoid sharing an identifier with their output wires. Emit Verilog for the synthesized designs and simulate with the YoWASP Yosys iCE40 cells_sim.v models. Use the first eight Stage 364 block 1 positions per head, 3,072 beats per variant.

Compare every exposed coded word, valid cycle and signed sum with Stage 455 references. Internal decoded bits can be absorbed into LUTs, so the RTL bench's hierarchical decode check is omitted here. An initial attempt to read that optimized-away bus failed on the baseline. The structural check in Stage 464 and observable output replay cover different properties. Simulation uses zero-delay gate models and continuous valid input after reset.

All twelve synthesized designs passed. Across the four modes per head, 36,864 signed lane sums were checked in total. The same input traces recur across modes.
