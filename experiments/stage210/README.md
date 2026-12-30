# Stage 210 — Reduce exception coefficient width

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python codes.py "$s"; done` and
`python pool.py`. Keep Stage 198 projection weights and integer alignment
unchanged. Replace the 434 × 12 output coefficients by codes. Shift
rounds to multiples of 2^(8−bits) with signed saturation. LUT uses
24 scalar Lloyd steps initialized at empirical quantiles and rounded
to integer levels, one shared table per bank. Score all candidates in
integer arithmetic. Preserve smaller-ID ties. The three seeds repeat
the two datasets, totaling 351,690 positions per configuration.

| Bank | Encoding | New hits | Base hits lost | Net correct change | Flips vs byte |
|---|---|---:|---:|---:|---:|
|SVD|Byte|218|2013|−1795|0|
|SVD|Shift 4|202|8300|−8098|55900|
|SVD|LUT 4|226|3240|−3014|20073|
|SVD|Shift 3|72|31416|−31344|133296|
|SVD|LUT 3|158|4158|−4000|26679|
|SVD|Shift 2|83|47826|−47743|152364|
|SVD|LUT 2|228|20242|−20014|114488|
|Direct|Byte|97|298|−201|0|
|Direct|Shift 4|133|413|−280|4341|
|Direct|LUT 4|89|323|−234|4212|
|Direct|Shift 3|96|655|−559|8717|
|Direct|LUT 3|90|355|−265|4972|
|Direct|Shift 2|171|3259|−3088|30393|
|Direct|LUT 2|63|391|−328|7538|

LUT preserves more base hits than shift at each matched width. Direct
LUT 4 loses 33 more net correct predictions than direct byte. SVD LUT 2
is especially sensitive to quantization. These are software results.
The packed coefficient payload alone is 2,604 bytes at four bits or
1,302 at two bits plus a 16- or 4-byte decode table.
