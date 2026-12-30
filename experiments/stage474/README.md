# Stage 474 — Lockstep gating under resets and input gaps

Run `python lockstep474.py` in the Stage 473 environment. Simulate original split3, bus and ahead concurrently with the same inputs. Compare coded bus, output valid, sums, held operands, partial products, products and all three lane-enable stages on every edge. Reject unknown reference values. Use one deterministic random trace per head (seed equals head number), forcing individual fields to zero with probability 0.3 and retaining random data during gaps. Synchronous resets can interrupt a four-term group. Restart term numbering after each reset.

All 72,000 cycles matched, including 1,012 reset cycles and 18,574 non-reset gaps. The test checks agreement with the original RTL even if arbitrary full-range operands cause signed wrap. Stage 473 independently checks native sums against the integer reference.
