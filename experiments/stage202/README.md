# Stage 202 — Resident coefficient bank and suffix bounds

Use the Stage 200 tools and `source ../stage34/env.sh`. Run
`for b in svd direct; do for m in full compare; do python resident.py "$b" "$m"; done; done`
then `python collect_bank.py`. Each seed-117 design holds its own
434 × 12 signed byte coefficient ROM. During setup supply the twelve
aligned 33-bit projections in reverse order. The sign selects the
column minimum or maximum coefficient. Multiply and accumulate the
negative suffix bounds in 44 bits. Wait two drain clocks before the
first candidate in compare mode. Full skips this wait and synthesis
eliminates the bound path.

Supply the candidate row and signed gap to the best outside score at
start, holding the row until done. Synchronous reads begin at start.
The Stage 201 two-stage engine consumes a product per clock after fill.
Repeat for 434 rows. Check termination clock, rejection and every
surviving score against exhaustive integer arithmetic on the Stage 200
24 text vectors, 24 negations and zero tie per bank. All passed.

| Bank | Mode | LC | RAM | Median MHz | Text µs | Negated µs |
|---|---|---:|---:|---:|---:|---:|
|Both|Full|1000|14|72.89|89.48|89.48|
|SVD|Compare|2099|17|75.03|55.51|74.02|
|Direct|Compare|2092|17|74.37|65.73|73.61|

Times include setup, memory reads, pipeline fill and decisions based
on three unconstrained HX8K CT256 routes. CSV text and negated columns
sum cycles over 24 scans each. The tie costs 6,524 clocks with screening
and 6,522 without. On text, screening reduces estimated scan time by
38.0% for SVD and 26.5% for direct. The extra multiplier is idle during
scanning. Base scores, aligned projections, row sequencing and final
winner reduction remain external. No end-to-end or board timing.
