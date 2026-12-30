# Stage 207 — Combine base and exception scoring without a score FIFO

Use Stage 200 tools with `source ../stage34/env.sh`. Run
`python joint.py svd && python joint.py direct`, then
`python ../stage206/results.py 207`. The top accepts a start pulse
and 24 input words held for 16 clocks each as in Stage 206. Wait for
done before the next start. Only quantized hidden features are supplied.

Run the four-lane Stage 184 table generator and Stage 206 projection
in parallel. The Stage 188 seed-117 weight-four head shares one prefix
across all 434 exceptions. Schedule that prefix last, with unmodified
IDs first and bank IDs in coefficient order. The first 1,614 scores
establish the best outside ID and score. For each subsequent ID,
freeze the prefix engine including its RAM enables, launch Stage 205's
packed 15-bit bank, then resume when the margin is available. Retain
the largest surviving margin over the outside score, preferring smaller
vocabulary IDs at equality. Holding one row avoids buffering 434 scores.

The base schedule takes 3,336 clocks. Projection and bound setup finish
before any exception launch. Each exception adds 4 to 15 clocks.
Compare all 2,048 base scores exactly once, final winner, best margin
and done cycle on all 51 Stage 206 vectors per bank. All passed.
The zero vector takes 9,846 clocks and selects ID zero.

| Bank | LC | RAM | Median MHz | Text µs | Negated µs | Winners changed vs base / 51 |
|---|---:|---:|---:|---:|---:|---:|
|SVD|4836|32|65.39|117.85|139.75|25|
|Direct|4734|32|67.18|132.86|137.14|13|

Both designs use all 32 HX8K RAM blocks. Times divide mean cycles
of each 24-vector subset by median register frequency across three
unconstrained CT256 routes. They include projection, table loading,
scoring and winner selection. Feature extraction, activation
quantization, external I/O timing and board testing are excluded.
The small text sample has longer scans than the full Stage 209 corpus.
