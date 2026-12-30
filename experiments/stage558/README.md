# Stage 558 — Compare conventional four-token mixers

Run `python baselines558.py`. Reuse Stage 556 samples, update budget, embedding and classifier initialization. Linear and tanh learn four coefficients and a bias per channel. Dense applies a 256-to-64 affine transform and ReLU. Real uses continuous embeddings. Hard uses signed ±1 features with the same sigmoid-based straight-through method scaled to that range. Parameter counts differ and the common schedule may disadvantage some architectures.

| Mixer | Input | 329 NLL | Top-1 | 364 NLL | Top-1 |
|---|---|---:|---:|---:|---:|
|Linear|Hard|2.9560|.3827|2.8133|.3989|
|Linear|Real|2.7695|.4177|2.6268|.4371|
|Tanh|Hard|2.9524|.3828|2.7993|.4008|
|Tanh|Real|2.7514|.4289|2.5967|.4507|
|Dense|Hard|3.1712|.3522|2.9967|.3694|
|Dense|Real|2.9988|.3969|2.8388|.4195|

Stage 556 hard bound beats all three hard mixers on both metrics, but real tanh beats hard bound. Soft flat has lower NLL than all listed mixers. Compare against the count baseline before attributing these results to context generalization.
