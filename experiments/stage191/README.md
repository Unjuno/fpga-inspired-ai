# Stage 191 — Balance training load over 63 prefix slots

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python balance.py "$s"; done`
and `python summarize.py`. Retain the 64 most frequent private slots
and Stage 188 weight four. Compare three ways to use slots 65–127.
Private reproduces the Stage 188 binary and puts all remaining IDs
in slot 128. Stripe distributes the other observed targets round-robin
in descending frequency order. Greedy puts each in the least loaded
slot, breaking ties by slot number. Both reserve slot 128 for unseen IDs.
Load counts training positions per slot among slots 65–127 only.
All heads used 128 distinct prefixes. Expanded files follow Stage 177.

| Policy | Load range | Stage 124 accuracy / NLL | Stage 112 accuracy / NLL | Hits ranks 65–127 (124 / 112) |
|---|---:|---:|---:|---:|
|Private|16–52|30.09% / 3.327|28.04% / 3.386|183 / 558|
|Stripe|36–88|29.36% / 3.400|27.54% / 3.460|1 / 1|
|Greedy|52–53|29.71% / 3.391|27.82% / 3.452|47 / 138|

The CSV uses Stage 190 band names for comparability even when assignment
changes. All methods had zero hits below the first 127 ranks. Balancing
load reduced recall in the middle band and increased NLL. The changed
policies also move the unseen IDs into a dedicated slot, so differences
from private cannot be attributed to load spread alone. These are FP32
evaluations. Equal program lengths do not guarantee identical timing.
