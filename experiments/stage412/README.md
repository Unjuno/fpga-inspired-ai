# Stage 412 — Queue and 14-bit dispatch controller together

Run `python combined412.py` here with Stage 407 dependencies. Connect
Stage 410 issue to Stage 407's two-stage selector. Carry the request ID
through matching registers. Both modules mark the same contexts busy.
The testbench checks that each issue is accepted by the selector. The
completion source supplies the selected arm, context and 14-bit feedback
from Stage 406. As before, grants are consumed without backpressure.

For each depth compare all 6,144 grants with the expected request ID,
context, arm and probe flag and check input ready every cycle. All
passed. Cycle totals include one reset per 96-request stream. Three
HX8K CT256 seeds per depth, automatic pins, 50 MHz target.

| Depth | Cells | Median MHz | Seeds meeting target |
|---|---:|---:|---:|
| 1 | 1270 | 74.79 | 3/3 |
| 8 | 1509 | 67.36 | 3/3 |
| 16 | 1803 | 49.13 | 1/3 |

The combined depth-16 design missed the target twice despite all three
standalone depth-16 routes meeting it. Depth 8 is the deepest combined
variant tested that met 50 MHz across seeds. These results cover control
logic and trace-driven feedback only. No inference engine was routed.
