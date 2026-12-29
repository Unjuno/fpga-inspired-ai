# Stage 172 — Stripe product tables over independent RAMs

Run `source ../stage34/env.sh && python stripe.py` with Stage 165 tools.
Keep Stage 168 head 116 and 10-bit multipliers. Fill 384 entries in
ascending order. Group g occupies bank g modulo L and slot floor(g/L).
For reads present the slot on group_id and L four-bit center IDs, one
per bank. Each group is stored once. Each bank accumulates its groups
then a registered tree combines the banks. Check all 2048 outputs against
Python for the same first position as Stage 168. Three HX8K route seeds.

| L / RAMs | Cycles incl. fill | LC | Median MHz | Estimated µs |
|---:|---:|---:|---:|---:|
|2|24963|574|81.9|304.7|
|3|16771|639|84.3|199.0|
|4|12675|706|81.9|154.8|
|6|8579|836|87.1|98.5|
|8|6531|972|86.4|75.6|

Cycles = 384 + 49152/L + 3. Compared to the Stage 168 serial reader,
two banks nearly halve cycles at the same RAM count. The eight-bank
case needs 32 index bits each clock. Estimates assume external IDs and
products arrive on time and exclude board I/O and winner selection.
