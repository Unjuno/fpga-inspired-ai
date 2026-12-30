# Stage 370 — Independent KV banks for variable-length lanes

Can a SIMD decoder replace finished requests without changing greedy output?
Stage 353 now optionally takes lane-specific rotary positions and bank indices.
Each prefilled request owns a full 110,592-byte FP32 KV bank. Inactive lanes
run the backbone on a shared scratch bank, sequentially, and skip the head.
The first token comes from the prefilled hidden state at tick zero. A tick
then advances every live lane by one token. Length-one requests bypass issue.

Fixed waits for an entire wave. Refill immediately reuses free lanes on the
next tick. Sorted and longest apply stable descending cap order to fixed and
refill respectively. Widths 4 and 8 use tiles 96 and 32. Across three seeds,
four groups of 35 Stage 364 prompts, both widths and four policies, all 3,360
prefix comparisons matched standalone fused greedy decoding. This checks IDs
only. It does not establish bitwise equality of intermediate tensors.

Run in this directory on the Stage 353 AVX-512 CPU setup.

```sh
source ../stage34/env.sh
python refill370.py
```
