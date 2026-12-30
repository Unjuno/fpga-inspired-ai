# Stage 214 — Quantization-aware exception fine-tuning

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python qat.py "$s"; done` and
`python report.py`. Freeze the direct rank-12 model's base, projections,
integer scaling and Stage 210 coefficient LUT. Start with its byte
coefficients. Compare frozen nearest codes with three extra epochs of
Adam at 0.15 in integer units using the Stage 192 weight-four loss.
Post rounds after training. Aware uses nearest LUT values in the forward
pass and straight-through gradients. The paired runs use identical
minibatches. Both use integer-derived features with floating-point
training logits and integer evaluation.

| Bits | Training | Overrides | New hits | Lost | Net vs base |
|---:|---|---:|---:|---:|---:|
|2|Frozen|8500|63|391|−328|
|2|Post|3202|37|143|−106|
|2|Aware|2930|63|160|−97|
|4|Frozen|8631|89|323|−234|
|4|Post|5785|58|187|−129|
|4|Aware|6100|82|205|−123|

Across Stage 210's 351,690 repeated positions, aware training recovers
more new hits than post but also loses more base hits. Its net advantage
over post is only nine and six predictions. No variant improves total
accuracy over bypass. These models have not been routed.
