# Stage 124 — Fixed shift transfer and one-bit prediction

Run `source ../stage34/env.sh && python predict.py` here. Rebuild tokens.npz
with `python snapshot.py` from a checkout containing db7a859. Use the
Stage 116 trained heads and Stage 123 depth-two integer screening on
30,624 Stage 112–123 text positions per head. These new documents reuse
code patterns from earlier stages. Counts pool 91,872 head-position pairs.

Compare fixed shifts and Stage 123 adaptive scaling against choosing
18 if any positive score would overflow at 16, otherwise 16. Positive
uses the whole vector, prefix uses only the first row of each of 16
banks, previous uses the preceding position's whole-vector flag and
starts each 96-token window at 18. Wide counts shifts greater than 16.

| Mode | Wide | Positive clip | Negative clip | Top-five set errors |
|---|---:|---:|---:|---:|
|Fixed 16|0|0|60303|6|
|Fixed 18|91872|0|0|12|
|Adaptive|60329|0|0|7|
|Positive|0|0|60303|6|
|Prefix|0|0|60303|6|
|Previous|957|0|59857|6|

No positive overflow occurred at 16. The prefix and previous predictors
therefore have no evidence of positive-event recall. Each observed error
already lacked a necessary candidate. Differences of one event should
not be interpreted as reliable superiority.
