# Stage 416 — Capacity partitioning versus arbitration

Run `python factor416.py` here with Stage 415 dependencies. Cross shared
and private storage with oldest-eligible and round-robin arbitration under
the same in-order ingress and completion model. Total slots equal six
times the depth column. Shared oldest is checked against Stage 410's
independent reference and RTL. Private round-robin is checked in Stage
415. The other two combinations are Python counterfactuals.

| Order / slots | Private RR | Private oldest | Shared RR | Shared oldest |
|---|---:|---:|---:|---:|
| Phase 6 | 393 | 393.5 | 302.5 | 304 |
| Phase 12 | 346 | 346.5 | 231 | 232 |
| Phase 24 | 256.5 | 257.5 | 193 | 193 |
| Phase 48 | 193 | 192.5 | 192.5 | 192 |
| Mixed 6 | 260.5 | 260 | 202 | 203 |
| Mixed 12 | 214.5 | 214.5 | 182 | 182 |
| Mixed 24 | 186 | 186 | 178 | 178 |
| Mixed 48 | 178 | 178 | 178 | 178 |

Median cycles to drain 96 descriptors. At 12 slots in phase order,
sharing saved 115 median cycles under RR. Changing priority alone moved
either median by at most one cycle there. The penalty shrank at 48 slots.
The comparison does not account for frequency or storage implementation.
