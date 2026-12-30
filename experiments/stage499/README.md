# Stage 499 — Route the memory window with the dispatcher

Run `python route499.py` and `python report499.py`. Route head 116 for HX8K CT256, automatic pins, seeds 4–6 and 50 MHz target. Include the reorder storage, queue and folded head. Exclude external memory. Time estimates divide Stage 497 median cycles by median internal MHz. Delays are fixed in design cycles so the comparison assumes a clock-relative service model.

| Slots | Cells | RAM blocks | MHz | Jitter µs | Tail µs |
|---|---:|---:|---:|---:|---:|
|1|652|0|106.56|37.41|23.38|
|2|703|0|107.28|21.83|18.96|
|4|902|0|101.49|13.80|18.21|
|8|754|3|105.31|9.99|13.80|
|16|794|3|101.85|10.33|10.78|

Automatic RAM inference changes the logic cost at eight slots. The fastest tested depth under jitter differs from that under tail delays. No board timing or physical memory throughput is claimed.
