# Stage 216 — Tagged successor RAM in RTL

Run `source ../stage34/env.sh && python replay.py` with Stage 200 tools.
For Stage 215 context two and 256 entries without confirmation, store
a valid bit, the high three bits of the older ID, all 11 bits of the
recent ID and the 11-bit successor. The 8-bit address plus recent ID
uniquely determines the omitted low eight older bits by subtraction
modulo 256. A 26-bit row fits two parallel 16-bit-wide block RAMs.

Assert first on the first start of each window, allowing 256 clocks
for clearing. Thereafter present only the previous true target at
start. Write its completed transition, shift the history and read
the new address on the following clock. Check the registered entry
one cycle later. This order also handles repeated writes to one slot.

A second Python reference tracks the last position per address. It
and RTL agree with Stage 215 at every position. There are 8,404 hits
on 30,305 Stage 124 positions and 22,689 on 86,925 Stage 112 positions.
Hits here count valid suggestions, including incorrect ones. The same
three unconstrained HX8K routes are listed for both datasets. Median
register frequency is 144.97 MHz with 163 logic cells and two RAMs.
These are standalone estimates without I/O or board timing.
