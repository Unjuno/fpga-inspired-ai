# Stage 406 — How many bits does feedback need?

Run `python precision406.py` here. Replay Stage 401 fixed-arm timings on
each path with separate states for CPU count and cap. Quantize whole
microseconds by unsigned right shift (range_bits minus bits), then saturate
to the selected width. Compare decisions with 20-bit unshifted replay.
Every replay consumes only its own selected arm's sample, so one changed
choice can affect later comparisons. Timing totals reuse recorded calls
and exclude feedback processing. The 78 rows cover 39 formats on two paths.

| Bits | Unit in µs | Saturations | Changed decisions / 192 |
|---:|---:|---:|---:|
| 20 | 1 | 0 | 0 |
| 14 | 16 | 0 | 0 |
| 12 | 16 | 69 | 42 |
| 12 | 32 | 0 | 0 |
| 12 | 64 | 0 | 4 |
| 10 | 256 | 0 | 11 |
| 8 | 1024 | 0 | 19 |

Changing the unit trades rounding against saturation. The 14-bit and
8-bit routes in Stage 407 both cover samples below 262,144 µs before
clipping. The 12-bit, 32-µs option matched here but has half that range.
No claim of universal decision equivalence follows from this sweep.
