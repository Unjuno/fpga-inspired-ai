# Stage 113 — Feedback to limit merge traffic

Run `source ../stage34/env.sh && python spill.py` here. On Stage 112 inputs,
each bank buffers three entries and sends its winner. Return the rank-r
score among 16 winners as a threshold. Count second and third entries
meeting that threshold and simulate merging them with the winners.
Ranks below eight may discard a needed candidate. Rank eight preserves
the top eight scores among buffered rows, allowing tie substitutions.

| Rank | Stripe extra entries / errors (text) | Stripe extra / errors (uniform) | Graph extra (text / uniform) |
|---|---:|---:|---:|
|5|24661 / 113|947 / 7|0 / 0|
|6|40971 / 14|1567 / 0|6 / 0|
|7|63132 / 0|2020 / 0|373 / 3|
|8|100441 / 0|8732 / 0|3470 / 29|

The graph layout had zero errors throughout, including without feedback
in Stage 112. Counts exclude feedback bits, buffering and round-trip
delay. The simulation masks suppressed entries before the final merge.
