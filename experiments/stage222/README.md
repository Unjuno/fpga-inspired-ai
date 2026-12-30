# Stage 222 — Two-tier bypass in the combined head

Run `source ../stage34/env.sh && python combined.py` with Stage 219
tools. Use the Stage 221 four-clock decision. On a miss, begin feature
delivery on clock five. The 128-clock clear overlaps the mandatory
first miss. Preserve Stage 219's seed, three input windows and checks.

| Configuration | RAM | LC | Median MHz | Hits | Correct | Total cycles |
|---|---:|---:|---:|---:|---:|---:|
|Stage 219 single|17|1837|67.04|35|66|834855|
|Two-tier FIFO|20|2473|68.22|38|68|825132|

Each row covers the same 285 positions. At four clocks per probe plus
3,336 per miss, the 31,449 hits in Stage 221 imply 286,634,336 clocks
over 117,230 positions before external stalls. No feature extraction
or I/O is timed. The single- and two-tier timing estimates use three
unconstrained HX8K placements per design. No board measurements.
