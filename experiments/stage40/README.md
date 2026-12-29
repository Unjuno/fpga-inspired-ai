# Stage 40 — bank-balanced sparse projections

Run `source ../stage34/env.sh && python banks.py` with the Stage 38 environment.
Use the same pretrained model and test batches. For each row retain k largest
magnitudes globally or k/B per bank, where B is 2 or 4. Cyclic bank is the
column modulo B. XOR mixes this with the next log2(B) address bits.
The 72 rows include three projection groups, three retained fractions, two
layouts, two bank counts and two pruning policies.

Model one row at a time, one activation read per bank per cycle, independent
queues, no cross-row overlap. Sum maximum per-bank load over rows. Ignore
indices, stalls external to the banks, reduction time and routing. Evaluate
NLL via dense masked FP32, no fine-tuning. Cycles are modeled read slots only.

| Both groups, four cyclic banks | Global cycles | Balanced cycles | Global NLL | Balanced NLL |
|---|---:|---:|---:|---:|
|1/2|37161|31104|4.169902|4.169864|
|1/4|20938|15552|4.213014|4.235646|
|1/8|11932|7776|4.295374|4.354119|

Baseline NLL 4.171246. Balance achieves the read lower bound by construction
but can discard useful weights. At 1/8, 34.8% fewer modeled slots cost 0.0587
NLL relative to global pruning. Tiny differences at 1/2 on this repeatedly
inspected test set are inconclusive.
