# Stage 218 — Separate cache gains from residual corrections

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python ablate.py "$s"; done` and
`python report.py`. Score the integer base and Stage 210 frozen direct
four-bit model, then apply one of four overrides. None leaves the
winner untouched. Repeat emits the previous observed target on the
same valid matches as the ordinary cache. Confirm uses only reinforced
successors. Cache uses the last successor on every full tag match.
Stage 215's reset and teacher-forcing rules apply.

| Model | Override | Stage 124 accuracy | Stage 112 accuracy | Correct on 434 bank IDs, pooled |
|---|---|---:|---:|---:|
|Base|None|30.023%|28.090%|0|
|Base|Repeat|28.625%|26.937%|0|
|Base|Confirm|30.786%|28.910%|63|
|Base|Cache|32.908%|31.067%|393|
|Direct|None|29.947%|28.027%|89|
|Direct|Repeat|28.544%|26.867%|60|
|Direct|Confirm|30.711%|28.847%|152|
|Direct|Cache|32.827%|30.997%|453|

Base plus cache gains 2,623 and 7,761 correct predictions over base
on 90,915 and 260,775 positions respectively. Adding direct correction
to that combination increases bank hits by 60 but costs 254 total
correct answers. The simpler cached base is preferable for aggregate
accuracy here. Repeating the last token at matched positions reduces
accuracy. These are software evaluations of the same input windows
across three seeds. Wider transfer and generated histories remain open.
