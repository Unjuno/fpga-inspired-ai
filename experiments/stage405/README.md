# Stage 405 — Replicating the update logic across context banks

Run `python local405.py` here with Stage 403 dependencies. Each of six
single-context controllers evaluates its own decision and update. Only
the selected bank commits. The output mux selects the bank's arm and probe.
This removes the shared estimate selection from the update data path.

Repeat Stage 403's 4,329-cycle simulation including the 192 live decisions
and 2,048 stress commits. All decision checks passed. The same three
HX8K placement seeds gave 50.84, 53.03 and 55.59 MHz with 1,637 logic
cells and zero RAM blocks. Compared with the shared six-context variant,
replication added 378 cells (30.0%) and raised the median estimated clock
from 42.33 to 53.03 MHz. All three estimates cleared 50 MHz. The smallest
margin was under 1 MHz. Pins were unconstrained and external interface
timing, power, board behavior and end-to-end throughput remain unmeasured.
