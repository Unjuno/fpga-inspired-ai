# Stage 103 — separate internal and output normalization sensitivity

Run `source ../stage34/env.sh && python location.py` under Stage 102
conditions. Use its split table. Change only the three pre-attention
normalizations (n1), three pre-FFN normalizations (n2), final normalization
(norm), or all seven. Compare worst teacher KL over the three domains.

| Entries | Updates | n1 | n2 | Final | All |
|---:|---:|---:|---:|---:|---:|
|8|0|.0007093|.0001308|.002051|.002793|
|8|1|2.383e-6|3.535e-7|6.985e-6|7.136e-6|
|32|0|2.289e-5|8.459e-6|.0001275|.0001572|
|32|1|3.288e-9|1.706e-9|2.707e-8|2.866e-8|

The single final normalization has larger worst KL than either internal
group in all four comparisons. A positive scalar on the final projection
can change the output distribution without changing the exact ordering.
Stage 105 checks that distinction. These KL effects cannot be added.
