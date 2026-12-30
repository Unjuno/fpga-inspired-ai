# Stage 563 — Train a four-input selector for each context

Run the Stage 562 scripts. Each address uses four flags in low-to-high bit order. N is the number of training occurrences of this four-token context, D its distinct successors, P and Q the maximum count and network probabilities.

- Context uses N > 0, N ≥ 4, D ≥ 2 and N ≥ 16.
- Count uses N > 0, P ≥ 0.5, P ≥ 0.875 and whether the count winner repeats the latest input token.
- Joint uses N > 0, P ≥ 0.5, Q ≥ 0.5 and agreement of the winners.

For each address minimize the sum of its calibration losses plus 32 times the global calibration mean loss at each candidate weight. Empty addresses inherit the global optimum. Level 0 selects an expert, level 4 chooses from all 17 weights. Skip counts potential network omissions when the weight is 16 and the address can be formed without the network. Evaluation here computes both experts.

| Address | 329 level 0 NLL | 329 level 4 | 364 level 0 NLL | 364 level 4 |
|---|---:|---:|---:|---:|
|Context|2.2826|2.0839|2.2729|2.0470|
|Count|2.2813|2.0805|2.2613|2.0426|
|Joint|2.2832|2.0842|2.2654|2.0490|

All binary selectors trail the tuned mixture. Count level 4 wins on mean loss here, with top-1 .5804 and .5800. Joint requires both experts and provides no mean loss advantage. This comparison does not establish significance.
