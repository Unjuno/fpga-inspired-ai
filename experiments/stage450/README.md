# Stage 450 — Fit reversible XOR codes to integer head transfers

Stage 80 studied KV writes. Here the Stage 445 original stream uses one shared activation byte and four 6-bit weights per beat. Use the Stage 445 environment in each directory, source `../stage34/env.sh` and run `python code450.py`. For heads 116–118 separately, fit on 64 positions of Stage 352 block 4 and evaluate on 64 positions each of Stage 364 blocks 0 and 2. Reset wires to zero before each trace. Include the first word and omit any return to idle. Repeated static weights are known during calibration. These traces test new activations on the same heads.

For each field count changes of every nonempty XOR of up to 2, 3 or all input bits. Sort by calibration cost then mask number. Add each mask outside the span of previous masks until full rank. This greedy minimum-weight basis optimizes plain changes within the candidate set. Inversion is evaluated afterwards. maps.csv stores each forward table as hex bytes indexed by unsigned input pattern. Verify permutations including the unused minimum signed value, mapped to negative zero for sign magnitude.

| Code | 32 wires | 33 with word flag | 37 with five field flags |
|---|---:|---:|---:|
| Two's complement |2344006|2007678|1756016|
| Gray |2046353|1957074|1783963|
| Sign magnitude |2051117|1958538|1775699|
| XOR2 |1956512|1896907|1732574|
| XOR3 |1936404|1883969|1724519|
| Full |1925345|1873743|1717875|

For d changed bits on w wires, toggle the inversion flag if w−d+1 < d. Verify transmitted data changes and inversion recovery. Counts include flag transitions. Full coding saves 17.861% at fixed width or 26.712% with five extra wires. The extra benefit over binary with the same five flags is modest. No capacitance, internal activity or energy measurements.
