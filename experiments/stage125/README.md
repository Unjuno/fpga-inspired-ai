# Stage 125 — Integrated shift, saturation and selection

Run `python integrate.py` here with Stage 120 dependencies. Register
a signed 34-bit input product, round half toward positive infinity,
saturate to signed 12 bits and feed the parallel depth-two selector.
Supply a constant shift per stream. Dual uses bit 1 of the shift input
to select 16 or 18. Variable accepts 1–22. Drain two cycles after input.

Check rounding and clipping edges, signed extrema and random streams
against Python, then route on HX8K under Stage 120 conditions.
Initial simulation exposed unknown register contents on reset and
out-of-range generated edge inputs at shift 22. Explicitly resetting
the input registers and limiting stimuli to signed 34 bits resolved
these failures. Cases are per design and repeat across route seeds.

| Mode | Cases | LC | Median MHz |
|---|---:|---:|---:|
|Fixed 16|24|234|106.0|
|Fixed 18|24|227|101.3|
|Dual|48|283|91.3|
|Variable|525|478|56.6|

The dual design saves 195 cells relative to variable but still costs
49 more than fixed 16. These are single-bank post-route estimates.
They exclude dot products, scale multiplication, shift prediction,
inter-bank merge and board-level timing.
