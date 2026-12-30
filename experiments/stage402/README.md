# Stage 402 — Exploration period and feedback smoothing replay

Run `python replay402.py` here with the Stage 401 environment. Use measured
fixed-arm rows from Stage 401 for 160 paired path/configuration totals.
Read only the chosen measurement into each controller. Compare against
the same fixed rows selected by the capacity rule. This is offline replay
with no live switching overhead. The separately timed live policy calls
are summarized on stdout.

Context uses neither feature, cap alone, CPU count alone, or both.
Probe the three arms in order every 4, 8, 16, 32 or 128 visits.
Shift s updates the selected estimate by floor((sample − estimate)/2^s).
The probe excess column sums the forced calls' latency above the minimum
fixed observation on the same batch. It is a hindsight comparison.

With both features and shift one, cumulative elapsed ratios versus
capacity were 1.087, 1.049, 1.029, 1.029, 1.029 on path zero and
1.082, 1.052, 1.036, 1.036, 1.036 on path one in increasing period
order. Periods at least 16 are equivalent for these short histories.
Extra probes cost time on both paths. These traces cannot identify
the best refresh interval for a long-running deployment.
