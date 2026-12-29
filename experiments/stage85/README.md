# Stage 85 — check the 7/5 split on later repository text

Run `source ../stage34/env.sh && python confirm.py && python summarize.py`
in the Stage 84 environment. Use Stage 46–79 README files and top-level
Python files at b41cbaa. Same ASCII conversion, tokenizer and 96-token
windows as Stage 49, with the final incomplete target window excluded.
These documents were outside the Stage 84 evaluation set. Same model,
first two training batches of four calibration seeds. Measure teacher KL
with float64 log-softmax and first-choice disagreements. The four seeds
reuse the same 77952 Python and 31104 README positions.

| Domain | Seed | KL 6/6 × 10⁶ | KL 7/5 × 10⁶ | Flips 6/6 | Flips 7/5 |
|---|---:|---:|---:|---:|---:|
|Python|34101|32.20|23.77|113|132|
|Python|34102|29.41|26.46|104|130|
|Python|34103|31.15|25.75|121|138|
|Python|34104|30.05|28.65|111|141|
|README|34101|22.80|23.33|56|61|
|README|34102|22.47|25.97|45|54|
|README|34103|24.05|24.37|45|60|
|README|34104|24.72|28.81|44|69|

The 7/5 split lowered token-weighted mean KL on Python for every calibration
sample, raised it on README for every sample, and changed more first choices
in all eight comparisons. No universal preference for 7/5 follows from the
earlier worst-domain KL advantage. Flips measure disagreement with the
teacher, not correctness. Repeated project vocabulary and code patterns
limit transfer conclusions.

Stage 106 found that later edits to Stage 76 added 192 input positions.
`documents()` now reads frozen tokens. Run `python freeze.py` here with
commit b41cbaac1807aa96ee906f4824f7b04079b8a6ac available locally to rebuild
them. Replaying all 544 rows reproduced the original CSV byte for byte.
