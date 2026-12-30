# Stage 433 — Suppressing idle Transformer lanes

Stage 378 skipped output heads for idle lanes but still ran their entire
backbone at position zero. The opt-in COMPACT_LANES build collects issued
requests in original lane order after KV allocation. Preserve the original
lane for bank rotation and slot release. Only live requests advance. The
ordinary build retains its old API and execution path.

- Pad runs eight lanes including scratch work.
- Round compacts and selects the next width in 1, 2, 4, 8.
- Exact specializes for each live count 1 through 8 with output tile 32.
- Tile uses exact widths with tile 96 for up to four live lanes.

Run here with the Stage 381 single-thread AVX-512 environment to generate
Stages 433 and 434. The compilation disables FP contraction.

```sh
source ../stage34/env.sh
python gate433.py
```

Test heads 116 and 118, Stage 352 blocks 0 and 1, all Stage 393 profiles,
group sizes 8/16/64, and two pool budgets. The top-eight bound uses layout
8. The 32-slot stress case uses layout 7 and can block live requests for
pages. Compare against full 64-request padded decode in the instrumented
binary. All 576 trials matched padded IDs and all incremental normalized
FP32 hidden words. Histograms n1 through n8 count ticks by number of
issued requests. Timing in this table includes tracing. Stage 435 also
checks an independently compiled original path.
