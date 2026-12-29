# Stage 111 — Include coarse competitors in placement

Run `source ../stage34/env.sh && python coarse.py` here. Repeat Stage 110
graph placement using the top L six-bit scores on calibration inputs.
The layout column records L. Keep the same 16 banks and global eight-row
shortlist. Compare unordered FP32 top-five sets on 109,056 positions.

| L | Depth-one capacity conflicts | Depth-one errors | Depth-two errors |
|---|---:|---:|---:|
|5|8|87|0|
|6|0|0|0|
|8|0|2|0|
|12|11|11|0|
|16|1|1|0|

L=6 reduced the observed depth-one error count from 152 (dense top-five
graph) to zero. Including more competitors was not consistently helpful.
This sweep selects L on the evaluation corpus. Validate the fixed choice
on new inputs before treating it as a deployment rule.
