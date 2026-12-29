# Stage 50 — local repair after channel removal

Run `source ../stage34/env.sh && python refit.py` using Stage 49 inputs.
Freeze the Stage 48 masks. Each block independently fits its dense FFN
output on the first two Stage 34 A training batches (2304 tokens, seed
34101). Compare no repair, mean residual bias, per-output gain, and an
additive ridge correction to the retained down matrix. With retained
activations A and residual R solve (AᵀA + λI)Δ = AᵀR in float64 and merge
in float32. λ is ridge times mean Gram diagonal. Only bias adds parameters.
Training MSE uses original block inputs. Test uses the composed model.

| 96 retained | Archive NLL | Python NLL | README NLL |
|---|---:|---:|---:|
|Dense|4.171246|3.299543|4.006653|
|Unrepaired|4.156092|3.326053|4.032814|
|Bias|4.222090|3.237126|4.095517|
|Gain|4.181368|3.314830|4.022470|
|Ridge .001|4.171115|3.299023|4.006874|
|Ridge .1|4.173276|3.298686|4.008457|
|Ridge 1|4.180530|3.299249|4.019793|

Ridge .001 closely tracks dense NLL on all three sets. It loses the apparent
archive gain of unrepaired pruning. Bias improves Python while hurting both
other sets. The raw file includes the 144-wide comparison. Exploratory choice
after viewing these data. Similar NLL does not imply identical logits.
