# Stage 227 — Eight-token trigram veto in RTL

Run `source ../stage34/env.sh && python check_veto.py` with Stage 221
tools. Implement Stage 226's short3 filter as eight 11-bit registers,
a saturating history depth and six parallel comparisons. Clear before
the first generated token. Push each emitted token. On separate query
clocks supply one candidate per cycle and sample the registered veto.
The candidate is forbidden if appending it would repeat a trigram
fully contained in the last eight emitted tokens. Ignore query output
on clear and push cycles.

Use the 319 held-out 32-token suffixes as input traces. At each step
check candidates drawn from the recent history, actual next ID and
vocabulary endpoints. For four additional constant, alternating and
multiple-successor stress streams check every ID at every step.
All 341,925 decisions agreed with the software filter, including
1,593 blocked candidates. Three unconstrained HX8K routes use 343
logic cells, no block RAM and median 126.98 MHz. This is an isolated
filter. Integration must align the registered decision with score
and ID, including when a cache suggestion is rejected.
