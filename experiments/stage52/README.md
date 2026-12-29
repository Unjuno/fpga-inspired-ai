# Stage 52 — distribution fidelity after local repair

Run `source ../stage34/env.sh && python fidelity.py` in the Stage 49
environment. Use seed 34101 and 2304 training tokens for Stage 51's static
masks. Compare no correction and ridge .001. Evaluate teacher-to-student
KL in nats per target, top-one disagreement and target NLL difference.
Full-width identity controls passed on all domains. Raw CSV contains
nine widths, two repair settings and three domains.

| Width | Repair | Archive flips | README flips | Python flips |
|---|---|---:|---:|---:|
|16|yes|5.37%|6.03%|3.69%|
|32|no|27.64%|20.05%|21.38%|
|32|yes|1.56%|1.15%|0.80%|
|96|no|10.16%|7.13%|5.39%|
|96|yes|0.20%|0.29%|0.21%|

At width 32 with repair, KL is 0.001248, 0.001631 and 0.001235 respectively.
Even a small mean NLL change can accompany changed choices. These are
teacher-forced contexts, with 1024, 12672 and 26496 targets. No rollout
equivalence or independent generalization guarantee.
