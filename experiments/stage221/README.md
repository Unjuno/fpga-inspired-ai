# Stage 221 — Two parallel FIFO tiers in RTL

Run `source ../stage34/env.sh && python tiered.py` with Stage 216 tools.
Implement Stage 220's 3x128-2x128 two-way FIFO. Each tier uses 64 sets
with two consecutive RAM entries per set. The set stores the low six
bits of the oldest ID implicitly via the address. Compare all remaining
key bits. The third ID contributes zero to the address modulo 64 and
remains part of the tag. Rows contain 28 or 39 bits including validity
and the successor. One replacement bit per set toggles only on a miss.

Start records the prior transition, followed by two sequential reads
and the final selection. A longer hit has priority. Reset both tables
in 128 clocks on the first query. As in Stage 216, only previous
observations enter the module. On 30,305 Stage 124 and 86,925 Stage 112
positions all RTL decisions and suggested IDs matched Python, with
8,545 and 22,904 matches. Three unconstrained HX8K routes used 818
logic cells and five RAM blocks at median 84.81 MHz. Stage 216 used
two blocks with the same entry count and shorter keys. No board test.
