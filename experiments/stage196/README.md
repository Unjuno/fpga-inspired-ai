# Stage 196 — Compare exception winners at matched acceptance rates

Run `source ../stage34/env.sh && python gates.py && python report.py`.
Compare the Stage 194 activation SVD and Stage 195 directly trained
rank-12 banks, both rounded to int8 then reconstructed in FP32.
All base winners on these data are outside the bank. Subtract the base
winner score from the highest corrected exception score. Native (-1)
accepts positive gaps. For other rows take the highest gaps per seed
and dataset, rounding the requested count down and resolving equal
gaps by position. This offline comparison can force a negative gap.
It uses the evaluation distribution without target labels to rank gaps
and requires scoring every position. It is not a deployable threshold.

| Requested per thousand | Accepted per method | SVD hits / lost | Direct hits / lost |
|---:|---:|---:|---:|
|1|348|7 / 45|7 / 19|
|5|1755|15 / 77|36 / 81|
|10|3516|26 / 111|53 / 165|
|20|7032|35 / 214|101 / 313|
|50|17583|80 / 658|181 / 897|
|100|35166|207 / 1929|295 / 2350|

Across 351,690 positions including repeated seeds, native SVD accepts
33,121, adds 225 hits and loses 2,002 previously correct predictions.
Native direct accepts 8,285, adds 93 and loses 323. A false exception
prediction can replace an already wrong answer. Only lost correct
answers offset hits in accuracy. All tested rates reduce net accuracy.
