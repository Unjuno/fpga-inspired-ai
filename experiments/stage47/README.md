# Stage 47 — fixed-cardinality FFN isolation

Run `source ../stage34/env.sh && python fixed.py` as in Stage 46. Remove
exactly 48 or 96 of 192 channels per token and layer. Static removes groups
with lowest summed training mean squares. Dynamic ranks by max absolute
value, summed squares or summed squares weighted by squared down-column
norm. Native and calibration RMS orders, widths 4, 8, 16 and four calibration
sets (first two training batches of 34101–34104). One frozen model, one test
set. Mean NLL over widths and calibration sets below, with all 192 rows saved.
Native dynamic policies repeat identically across calibration sets.

| Removed | Order | Static | Max | Energy | Weighted |
|---|---|---:|---:|---:|---:|
|25%|native|4.158697|4.161334|4.161227|4.161055|
|25%|RMS|4.170018|4.170162|4.170202|4.170237|
|50%|native|4.153465|4.160221|4.162004|4.162335|
|50%|RMS|4.159577|4.162338|4.162601|4.162153|

Static wins all four aggregate comparisons. This differs from the favorable
RMS pattern under varying budgets in Stage 46. Dense reference 4.171246.
Repeated test inspection and a single pretrained model preclude claims of
improved generalization. Dense masking only, no runtime or energy result.
