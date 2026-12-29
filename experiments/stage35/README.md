# Stage 35 — layer-specific checkpoint placement under a fixed activation budget

Stage 34 proposed lifetime scheduling and planned buffer reuse. This isolates that
question on two small dense classifiers. Can nonuniform checkpoint spacing reduce
replay work at the same activation cap and effective batch size?

## Results

Each triple is **full / periodic / search**. Times are medians over five seeds of
mean milliseconds per SGD update. MAC counts cover replayed matrix products per
example only. Wins count paired seeds with search faster than periodic.

| Hidden widths | KiB cap | Microbatch | Replay MACs | ms/update | Wins |
|---|---:|---|---|---|---:|
| uniform | 96 | 32/64/64 | 0/16384/12288 | .728/.568/.546 | 4/5 |
| uniform | 160 | 64/128/128 | 0/16384/16384 | .511/.465/.466 | 4/5 |
| uniform | 224 | 64/128/128 | 0/16384/8192 | .511/.459/.438 | 4/5 |
| mixed | 96 | 32/64/64 | 0/18432/12288 | .752/.650/.580 | 5/5 |
| mixed | 160 | 64/128/128 | 0/18432/14336 | .549/.526/.519 | 3/5 |
| mixed | 224 | 64/128/128 | 0/18432/6144 | .546/.532/.508 | 4/5 |

Mixed at 224 KiB trades more of the available arena (213 vs 144 KiB)
for 66.7% less replay than periodic, with a 4.6% lower median update time.
Uniform at 160 KiB ties on replay and has a slightly higher median time.
The larger search space guarantees a weakly better planning objective,
but timing is uncontrolled and small differences may be noise.

Within each shape and seed all nine runs matched in test accuracy.
Median accuracy was 94.22% uniform and 93.33% mixed. Maximum absolute final
weight deviation from unsplit full storage was 5.99e-6 or less across 90 runs.
This compares aggregate accuracy only, without claiming identical predictions.

## Protocol

- Digits divided by 16, stratified 25% test, seeds 0–4. Eight bias-free tanh
  hidden layers of width 64 or (128,32,128,32,64,128,32,64), ten logits,
  softmax cross-entropy. FP32, SGD 0.12, 101 updates of 128 sampled with
  replacement. Same initial weights and samples per seed and shape.
  First update excluded from timing. Jobs shuffled within each shape and seed.
- Full retains all outputs and uses microbatching alone. Periodic stores every
  kth layer from the input for k=1 through 9. Search considers all 256 subsets
  of hidden outputs. Always retain logits. Choose largest feasible microbatch
  among 16/32/64/128, then least replay MACs, then smallest arena, then
  lexicographically earliest cuts. No timing or test accuracy used for selection.
- Each segment reserves its endpoint on a stack. Unsaved forward outputs alternate
  between opposite ends of the remaining space. During backward, replay the
  segment interior once into contiguous space above the stack, then pop the
  endpoint. Peak width is the maximum over segments of cumulative endpoint
  widths plus the larger of adjacent scratch demand and total interior width.
  Multiply by microbatch and four bytes to size the actual NumPy arena.
- The cap covers layer outputs including replay and forward scratch only.
  Inputs, parameters, gradient and loss temporaries, BLAS workspace and process
  overhead are excluded. Planning and initial allocation are outside timing.
  This does not establish RSS, Transformer, GPU or physical FPGA performance.
  A follow-up could compare shifted periodic grids and include backward workspace.

## Reproduce

From this directory on Python 3.12.14 (recorded CPU Intel Xeon Platinum 8573C)
run the following. The experiment overwrites [raw.csv](raw.csv). The cuts field
lists one-based retained hidden layers. Test splits overlap across seeds.

```sh
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
python -m unittest -v
python run.py
```

Tests compare all 512 shape/mask combinations to independent float64 gradients
on small inputs and check the budget and search objective for every cap.
