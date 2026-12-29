# Stage 82 — lane assignment on a time-multiplexed byte bus

Run `source ../stage34/env.sh && python serial.py` with Stage 80 dependencies
and SciPy. Serialize each 48-byte tensor over 4, 8, 16 or 48 byte lanes.
Hold beat membership fixed. Keep the first beat in order. For each next
beat use linear assignment to minimize training Hamming distance to the
previous beat, adding distance to the next token's first beat on the last
step. This greedy sequence does not guarantee a global minimum. Freeze the
per-layer, tensor and format permutations before evaluation. Check that
inverse reordering restores each original sequence exactly.

| Lanes | Gray native | Gray assigned | Native + inversion | Assigned + inversion |
|---:|---:|---:|---:|---:|
|4|44298903|41790321|37005248|36026797|
|8|44409855|40969591|37050351|35616905|
|16|44795515|40208897|37180670|35102012|
|48|34590521|34590521|30249866|30249866|

Evaluation totals over the same Stage 80 traces. At 16 lanes assignment
reduces Gray changes by 10.2% before inversion and 5.6% after inversion.
At 48 lanes no permutation is attempted. The plain versus inverted
columns use different wire counts. Extra routing costs are unmeasured.
The beats field counts compared beat pairs, skipping the first per sequence.
