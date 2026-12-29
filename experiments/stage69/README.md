# Stage 69 — final sum bit width and overflow

Run `source ../stage34/env.sh && python overflow.py` in Stage 67's environment.
Use its 16-lane nearest-even alignment with zero guard bits on each layer's
original dense inputs. Narrow the final sum only. Compare signed saturation
and two's-complement wrapping. Calibration uses the first two training
batches from Stage 34 A seed 34101. Other inputs are Stage 61 domains.

| Bits | Calibration overflows | Archive | README | Python | Worst relative RMSE sat / wrap |
|---:|---:|---:|---:|---:|---:|
|14|179693|80424|1026771|2026226|.300826 / 1.217638|
|15|23536|9785|130592|286940|.070416 / .579017|
|16|375|79|1633|7573|.004006 / .070752|
|17–20|0|0|0|0|0 / 0|

Counts pool layers, with 288 outputs per token. Relative RMSE uses
exponent-restored values before weight scale, maximum across layer and
domain including calibration. A sufficient bound per row is 31 times
the sum of absolute weight codes. Each alignment only reduces magnitude
or leaves it unchanged. This gives conservative widths 19, 20, 20
across layers. Seventeen worked empirically for final sums. Intermediate
sums and inputs altered by prior layers require separate checks.
