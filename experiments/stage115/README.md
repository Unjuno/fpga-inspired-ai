# Stage 115 — Static projection row selection

Run `source ../stage34/env.sh && python static.py` here. Rank vocabulary
rows by dense top-five frequency over the Stage 108 calibration inputs,
breaking ties by ascending ID. Project only the selected rows in FP32.
Compare with full FP32 scoring on Stage 112 inputs.

| Rows | Text first / set errors | Uniform first / set errors |
|---|---:|---:|
|8|8800 / 78454|323 / 30658|
|16|305 / 44280|256 / 20403|
|24|0 / 4908|6 / 625|
|31|0 / 2|0 / 28|
|32|0 / 2|0 / 28|
|64|0 / 2|0 / 28|
|128|0 / 1|0 / 0|

All 31 observed calibration rows preserve the first choice here, but
miss rare candidates. Rows beyond 31 have zero calibration counts.
The full tied embedding remains necessary for input lookup. Restricting
outputs changes probabilities and cannot support unrestricted sampling.
