# Stage 413 — From issue cycles to estimated wall time

Run `python estimate413.py` here after generating Stages 410, 411, 412
and 414. Divide the median simulated cycle count for each 96-request
stream family by the median of three routed clock estimates in MHz.
The resulting microseconds assume delays fixed in clock cycles at every
frequency. The last column evaluates a common 50 MHz clock only where
all three seeds met that target. A blank indicates insufficient margin.

For the standalone window, the fastest estimated phase result is at
depth 8 (3.53 µs). Mixed order favors depth 4 (2.42 µs). Depth 32 gives
the fewest cycles in both cases but projects to 3.69 and 3.42 µs.
At a common 50 MHz the cycle ranking instead favors depth 32.

This calculation uses separate medians and abstracts away clock-domain
crossings, real execution times, pin constraints and board variation.
It describes controller scheduling with a synthetic completion generator.
It cannot establish neural inference throughput.
