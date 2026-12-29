# Stage 175 — Collapse duplicate output codes

Run `source ../stage34/env.sh && python dedup.py` with Stage 173 binaries.
Group identical sequences of 24 IDs and order groups by smallest original
ID. Evaluate once per group, then map back. To get per-token log
probabilities subtract logsumexp over unique logits plus log group sizes
from each unique logit. Omitting those sizes changes the normalizer.

Across the two methods and 181,830 Stage 124 observations, every expanded
integer logit was identical and no first-choice IDs changed. The maximum
absolute FP64 log-probability discrepancy was 2.14e-14 or less. Naive
NLL sums understate the correct total by 1.59 nats (warm0) and 2.01
(warm4) across 90,915 observations each. Multiplicity correction matters
for exactness even when small on these texts. Deduplication preserves
existing ties and cannot restore unreachable IDs.
