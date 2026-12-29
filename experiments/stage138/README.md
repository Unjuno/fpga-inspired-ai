# Stage 138 — Isolate output width

Run `python ports.py` with Stage 137 dependencies. Keep the input serializer,
dot products, result holding capacity and eight-cycle issue interval fixed.
Increase output words per clock. Include Stage 137 controls below.
Each design checks 277 vectors. MHz is the median of three HX8K routes.

| Rows | 16-bit output lanes | Drain clocks | LC | MHz |
|---:|---:|---:|---:|---:|
|8|1|8|1113|158.4|
|8|2|4|1113|158.4|
|8|4|2|1113|154.9|
|16|2|8|2051|153.1|
|16|4|4|2051|150.5|

A wider bus finishes draining earlier but leaves the input rate unchanged.
Cell counts stay equal because all rows are still captured. The small
timing differences across three seeds do not establish a general penalty.
