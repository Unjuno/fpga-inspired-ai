# Stage 177 — Reserve three groups for output identity

Run `source ../stage34/env.sh && python reserve.py`. Repeat warm4 with
the last 12 features assigned by three successive four-bit chunks of
the vocabulary index (the last uses three bits). Train those centers
directly and keep the other 21 groups learnable. Each 27,648-byte file
holds FP32 centers in Stage 173 order and 21 groups of packed indices.
Use read_reserved in test_heads.py to regenerate the final three groups.
Run `python -m unittest -q` here to check exports from Stages 173, 174
and 177, including the number of distinct FP32 weight rows.

| Dataset | Targets pooled | Warm4 accuracy / NLL | Reserved accuracy / NLL |
|---|---:|---:|---:|
|Stage 124|90915|29.91% / 3.312|29.56% / 3.324|
|Stage 112|260775|27.69% / 3.376|27.58% / 3.384|

All three reserved heads have 2048 distinct assignment sequences and
2048 distinct FP32 rows. This removes ties forced by duplicate rows but
does not guarantee that every row wins on some input. It also removes
the full-code reuse of Stage 175. The accuracy cost is specific to the
chosen feature positions and model.
