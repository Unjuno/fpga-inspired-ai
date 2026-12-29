# Stage 37 — heterogeneous Transformer block mapping

Run from this folder with Python 3.12.14, PyTorch 2.16.0+cpu and restored
Stage 34 files. Run `source ../stage34/env.sh && python sweep.py`, then
`python summarize.py`. The archived inputs and test batches are reused.

Each of three blocks independently uses eager (E), Stage 34 selective FFN
recomputation (S) or nonreentrant block checkpointing (C). Evaluate all 27
routes at microbatch 12 plus homogeneous routes at 4 and 6. Workload A,
12 AdamW updates per job, shuffled order within four seeds. Raw JSONL retains
all step times, train losses, test NLL and deviations from a separate EEE
full-batch run per seed. Saved bytes are the largest first-step microbatch
autograd saved-storage measurement from a fresh model, not peak RSS.

## Negative selection result

Select by mean update time excluding step one on 34101 under each cap.
Compare the full menu and homogeneous subset. Both picked **the same route
at every cap**. Median of mean times on 34102–34104 follows.

| Cap MiB | Route | Microbatch | Saved MiB | ms/update |
|---|---|---:|---:|---:|
|12|EEE|4|11.93|50.235|
|16,20,24,28,32,36,40,48|SSS|6|15.02|49.656|

Across 132 jobs, maximum relative initial gradient L2 error 2.54e-7 or less,
maximum absolute final parameter difference 2.52e-5 or less, maximum
within-seed NLL spread 1.20e-7 or less. One tuning seed, one shape,
uncontrolled CPU clock and concurrent work. No evidence here for adding
heterogeneous routes to this selector. Mixed routes at smaller microbatches
remain untested. This is a short training comparison, not a convergence test.
