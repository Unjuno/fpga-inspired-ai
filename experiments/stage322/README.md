# Stage 322 — Transfer at each split

Replay the earliest Stage 321 calibration maximum so far on Stage 307 documents with head 116 using Stage 312. Average skips out of 30,816 positions over 12 paired initial masks. The initial evaluation is additional to the proposal budget. The report includes budget 0 and 16 and paired wins, ties and losses against hill.

Proposals | Hill | Shuffle | Adjacent | Similar | Distant
--- | --- | --- | --- | --- | ---
32 | 16889.25 | 16888.67 | 16893.17 | 16915.58 | 16903.00
64 | 16911.58 | 16901.00 | 16910.33 | 16911.83 | 16919.17
96 | 16917.33 | 16913.67 | 16925.58 | 16913.25 | 16923.67

Similar leads after the quartet rounds and trails hill at the end. Adjacent and distant each beat hill on nine of twelve starts at full budget. All starts share a previously examined corpus.

```bash
source ../stage34/env.sh
python transfer322.py
python report.py
```
