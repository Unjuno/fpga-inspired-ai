# Stage 377 — Live KV ownership under page reuse

Run `python check377.py` here. Replay each Stage 375 layout using a sparse
memory indexed by physical row and bank. Assign a fresh owner tag on each
lane admission. Write every new suffix entry before checking any read in
that tick. Retain stale entries after page release. Compare all reads against
the expected owner and logical index, including live entries from older ticks.

Across 864 configurations, 13,187,628 reads produced zero tag mismatches.
This tests aliasing and page recycling for the simulated access sequences.
It shares the address generator with Stage 375 and cannot detect a consistent
permutation of physical addresses. Numeric attention and RTL remain untested.
