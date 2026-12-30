# Stage 507 — Include ordered delivery in physical cost

Run `python price507.py` and `python report507.py` after Stage 505. The policy column in raw.csv is the number of output credits. Use the same routing assumptions and Stage 506 cycle counts. Median estimated times divide median cycles by median internal MHz.

| Credits | Cells | RAMs | MHz | Jitter µs | Tail µs |
|---|---:|---:|---:|---:|---:|
|2|1280|2|67.72|23.92|28.29|
|4|1529|2|70.70|15.03|17.76|
|8|1282|7|63.36|16.77|17.09|

The eight-credit store maps to five additional RAMs and uses fewer logic cells than four credits. It saves tail cycles but loses on jitter time. All three lag the per-word Stage 499 depth-16 baseline (10.33 µs jitter, 10.78 µs tail). No board-level frequency or power measurement.
