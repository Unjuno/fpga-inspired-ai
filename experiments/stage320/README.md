# Stage 320 — Paired effects of locking and rollback

Run `python effects320.py` with NumPy here. Use Stage 317 counts at pass boundaries. Within each start, average the locking difference across the two rollback settings and vice versa. Interaction is both minus rollback minus lock plus walk. Two further comparisons measure both against hill and walk. Wins count positive differences.

Resample 12 paired starts with replacement 20,000 times using seed 320. These percentile intervals describe sensitivity to starting placements for fixed documents and a single head. They omit variation over documents and heads and have no multiple-comparison adjustment.

Transfer contrast | Mean skips | Central 95% | Wins / ties / losses
--- | --- | --- | ---
Locking at 32 | 21.00 | −8.33 to 50.08 | 10 / 0 / 2
Locking at 96 | −0.58 | −7.00 to 6.04 | 4 / 1 / 7
Rollback at 96 | −0.67 | −5.13 to 3.21 | 7 / 0 / 5
Interaction at 96 | 0.17 | −11.92 to 13.58 | 4 / 0 / 8
Both against hill at 96 | −0.58 | −8.42 to 7.75 | 6 / 0 / 6

The first-pass locking advantage is sensitive to starting placement. No final contrast separates clearly from zero here.
