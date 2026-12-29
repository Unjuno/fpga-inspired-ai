# Stage 170 — Train with fixed sharing from the start

Run `source ../stage34/env.sh && python direct.py`. Freeze Stage 116 hidden
features. Train 24 × 16 four-coefficient centers directly from next-token
labels for ten epochs. Use the same seed-specific shuffles, AdamW at 0.01
and batches of 512 as the dense reference. No teacher or dense initialization
is required to fit the shared head. Random draws independent IDs. Balanced
uses a random permutation modulo 16 for each group. Rotate takes consecutive
four-bit windows around the circular 11-bit output index.

| Method | Accuracy | NLL | Dense-to-head KL |
|---|---:|---:|---:|
|Dense|30.21%|3.315|0|
|Random|29.22%|3.662|0.551|
|Balanced|29.79%|3.652|0.561|
|Rotate|27.08%|3.607|0.545|

Pool 90,915 Stage 124 within-window targets across seeds 116–118.
NLL and KL columns in raw.csv are sums in nats. Balanced ranks best for
shared accuracy while rotate has lower NLL. Training materializes dense
matrices. These are head-only experiments.
