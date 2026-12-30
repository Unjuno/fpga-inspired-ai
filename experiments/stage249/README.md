# 249 — Greedy feedback through the integrated head

Wire Stage 247's 256-row serial cache to Stage 238's integer scan engine.
Hold prefill high through the 63rd included ID, with prediction enabled
starting on that ID. Pause 256 clocks after the first ID. Feed subsequent
RTL winners back with writes disabled. A hit with two counts of one
launches the full scan. Other pairs launch a two-score scan.

Take every 64th prompt from the Stage 248 ordering at seed 117.
Transformer features are precomputed on the software greedy trajectory.
Icarus checks each feedback winner, emitted score, score count and done
cycle. The 352 outputs across 11 prompts include 89 singleton hits,
61 pair scans and 202 full scans (21 weak pairs). Total 703,644 clocks
including prefill and clearing exactly matches this Stage 248 subset.
This subset has a different scan mix from the pooled experiment.

Three HX8K CT256 routes use 2,666 logic cells and 22 RAM blocks. Median
estimated frequency drops to 50.25 MHz from Stage 238's 65.25 MHz.
The policies and protocols differ. No end-to-end speedup follows from
cycle counts alone. Transformer, quantization and I/O are outside this RTL.

Use Stage 200 tools and run `source ../stage34/env.sh && python integrated.py`.
