# Stage 212 — Reassign LUT entries using projection correlations

Use Stage 210 dependencies with `source ../stage34/env.sh`, then
`for s in 116 117 118; do python compensate.py "$s"; done` and
`python report_comp.py`. Keep each Stage 210 LUT fixed. Build the
uncentered Gram matrix of the 12 integer projection outputs on training
features. For each row, cycle over coordinates and choose the code
minimizing total squared discrepancy from the byte correction on those
inputs. Stop after 12 sweeps or unchanged assignments. Verify the
objective never finishes above its initial value. The ratio column
is final divided by initial squared error, set to zero for byte controls.

| Bank | Bits | Error ratio range | New hits | Lost | Net vs base | Flips vs byte |
|---|---:|---:|---:|---:|---:|---:|
|SVD|4|0.951–0.962|254|3334|−3080|28979|
|SVD|2|0.957–0.970|214|23803|−23589|123294|
|Direct|4|0.228–0.252|99|358|−259|4032|
|Direct|2|0.245–0.326|82|589|−507|9764|

All four software variants lose more net correct predictions than
their Stage 210 counterparts despite lower training error. Direct
four-bit reassignment gives fewer flips but loses 35 additional base
hits. Squared error on all logits gives no guarantee about their
ordering near the maximum. No additional hardware resources assumed.
