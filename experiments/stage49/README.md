# Stage 49 — distribution shift reverses the apparent NLL gain

Run `source ../stage34/env.sh && python transfer.py && python summarize.py`
using the Stage 48 environment. Source snapshot at commit 2a2972d.
Use Stage 35–45 README files and all top-level Python sources per stage,
in filename order, as two new evaluation domains. Use Stage 29 ASCII
replacement and tokenization. Score complete 96-target windows without
overlap in targets, reset context per window and drop incomplete tails.
Static pruning as in Stage 48. Compare ten random group masks per width.

| Text | Targets | Dense | Static −48 | Random −48 mean | Static −96 | Random −96 mean |
|---|---:|---:|---:|---:|---:|---:|
|Python|26496|3.299543|3.306863|3.317688|3.326053|3.361699|
|README|12672|4.006653|4.018938|4.023406|4.032814|4.056625|

Both static variants lose to dense in both domains, reversing Stage 48's
archived NLL ordering. Both beat average random pruning. Some individual
random masks beat static. This is a small repository-specific transfer probe,
with repeated code patterns and related topics. No broad benchmark claim.
The first preprocessing attempt failed on Unicode outside the vocabulary
before scoring. ASCII replacement follows the archived corpus pipeline.
