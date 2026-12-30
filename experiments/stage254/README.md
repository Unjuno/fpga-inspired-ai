# 254 — Fixed-history truncation audit

Run `source ../stage34/env.sh && python compare.py`. Use Stage 252
policies on the same 32 reference suffix positions per prompt. Add
384 synthetic windows with independent uniform draws over 2, 3 or 4
IDs (seed 254). Count clipped masks, changed successor state, changed
scan type and changed decision descriptor. The descriptor is full scan,
singleton plus ID, or pair scan plus ordered IDs. Different descriptors
can still produce equal winners. No neural scoring here.

|Selection|Earlier descriptor changes / 10208|Newer / 10368|Stress / 12288|
|---|---:|---:|---:|
|n2|1193|858|5105|
|n3|113|56|711|
|n4|109|48|150|
|n8|46|22|1|
|n62|0|0|0|
|o4|945|675|1711|

For n4 the repository queries contain 1,774 clipped masks, 308 changed
states and 157 changed scan types. Equal Stage 252 match totals do
not guarantee equivalent hardware decisions. Even n8 changes 68
repository decisions.
