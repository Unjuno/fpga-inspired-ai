# Stage 339 — Formal rank equivalence

Extract the combinational rank assignments and retirement expression from each of the ten Stage 334 and 336 generators. Feed four independent distances in 0 through 32 and a nonempty prefix of one through four occupied slots. A reference loop visits newest to oldest and replaces its winner only for a strictly smaller distance.

Yosys SAT proved the mismatch flag always zero for every design. The symbolic domain has 4 × 33⁴ = 4,743,684 assignments per design, including ties and arbitrary legal values in unused slots. This count is the domain size. The proof covers combinational ranking only. Sequential updates, pipeline alignment and continuous operation are tested separately in simulation.

Run here with the Stage 200 tools.

```bash
source ../stage34/env.sh
python prove339.py
```
