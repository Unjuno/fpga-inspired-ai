# Stage 190 — Localize the rare recall gain

Run `source ../stage34/env.sh && python bands.py`. Partition the 128
prefix hot model's vocabulary by Stage 185 training rank. Top64 and
private (ranks 65–127) have individual slots. Shared_seen contains
434 other IDs with training targets. The 1,487 unseen IDs use the same
last slot as shared_seen. Check FP32 and integer winners at weights
1, 4 and 16 across all three seeds on both evaluation sets.

No prediction came from shared_seen or unseen in any run. Every rare
hit was among the 63 private IDs. At weight four the integer head
correctly identified 181/3,669 (4.93%) and 567/10,914 (5.20%) targets
in that band on Stage 124 and Stage 112 respectively. Stage 189's
aggregate recall improvement therefore has limited coverage. This
observation concerns evaluated inputs and does not prove that shared
IDs can never win.
