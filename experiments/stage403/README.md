# Stage 403 — Fixed-point history controller and timing failure

Run `python rtl403.py` here with the Stage 401 Python environment plus
Icarus, yowasp-yosys and yowasp-nextpnr-ice40 on PATH. Uses Stage 206
simulation and route helpers. Target HX8K CT256, 50 MHz, automatic pins.

The selector holds three 20-bit latency estimates, a four-bit visit counter
and a warm flag per context. The sum is widened to 21 bits before dividing
by two. A context is externally selected and held for one decision until
commit. Zero, one and two identify bulk, s2 and s4. Provide a valid index
and saturated sample as in Stage 401. There is no outstanding request queue.

Icarus compares arm and probe at every non-reset cycle. The six-context
version replayed all 192 aware decisions, including the path reset.
Both variants then processed 2,048 synthetic updates with stalls, ties,
full-scale values and phase wraps. All decision checks passed.

| Contexts | Logic cells | RAM | Routed estimates in MHz |
|---|---:|---:|---|
| 1 | 271 | 0 | 55.48, 55.65, 63.75 |
| 6 | 1259 | 0 | 39.87, 42.33, 42.78 |

The six-context shared update path missed 50 MHz on all three seeds.
The route helper permits timing failures so these results remain recorded.
Only the controller was routed. No board or decoder clock was measured.
