# Stage 178 — Reuse the learned prefix and add the ID suffix

Run `source ../stage34/env.sh && python split.py`. Read the Stage 177
reserved heads. Use the Stage 174 six-bit center, eight-bit activation,
ten-bit multiplier and signed 16-bit table path. Group outputs by their
first 21 assignments. Compute those sums once, then add the final three
terms selected by the low, middle and high vocabulary ID chunks.
Compare all integer scores with the full 24-term computation.

| Seed | Prefixes | Largest group | Reads per position | Accuracy |
|---|---:|---:|---:|---:|
|116|972|75|26556|29.23%|
|117|791|128|22755|29.92%|
|118|1111|125|29475|29.23%|

Each head uses 30,305 Stage 124 targets. All 186,193,920 score comparisons
matched (90,915 × 2048). Accuracy pooled across heads is 29.46%, versus
29.56% for Stage 177 FP32. Read counts are 21 per prefix plus 6144 suffix
reads versus 49152 direct. They exclude index fetches, buffering and
broadcast. First-choice flips in the CSV compare against the FP32 head.
