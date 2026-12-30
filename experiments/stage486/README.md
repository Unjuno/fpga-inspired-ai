# Stage 486 — Check automatically inferred queue storage after mapping

Run `python inferred486.py` using Stage 484 tools. Repeat the blocked 16-word burst gate replay on Stage 482's shift and ring designs. Count SB_RAM40_4K instances in the emitted netlist and compare against routed RAM counts. The six-entry ring maps to three RAMs, the four-entry ring and both shifts to zero.

All four mapped designs match the corresponding Stage 484 prefetch implementations in externally checked outputs, peaks, stalls and completion cycles. The simulation uses zero-delay primitives on head 116. Timing closure and correctness under arbitrary reset interruptions are separate questions.
