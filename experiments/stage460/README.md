# Stage 460 — Select schedule restarts on calibration alone

Run `python restart460.py` then `python report.py` with Stage 458 setup. Prior uses the Stage 447 joint order and refitted full code with either-zero gating. Search from original and joint orders plus eight random starts per head (NumPy generator seeded by head ID). Select minimum calibration cost among two or ten starts per head, taking the earliest tie. starts.csv records all candidates. Evaluate fixed choices on Stage 364 blocks 1, 3, 4 and 5, using 16 windows of 32 positions per block. These blocks are separate from the short Stage 458 evaluation. Each policy covers 6,144 positions. Counts reset between blocks.

| Policy | Total changes | Lower than prior out of 12 | Reduction |
|---|---:|---:|---:|
| Prior |236697179|0|0%|
| Original start |236082523|12|0.2597%|
| Joint start |236269918|9|0.1805%|
| Best of two |236189416|9|0.2145%|
| Best of ten |235968365|12|0.3079%|

Best of two loses to always starting from original order. Eight extra starts change the selection only for head 118. The small aggregate gain depends on that head. The heads share a backbone and repeat static weights. These paired comparisons do not establish independent replication or energy savings.
