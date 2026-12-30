# 234 — Tournament arbitration

Stage 220's two 128-entry, two-way FIFO tables can both match but disagree.
Per seed this happens 431 times on stage124 (281 long wins, 115 short)
and 1,304 times on stage112 (854 long, 338 short). Neither may be correct.
Use the sole hit when available. On disagreement select by history length,
defer to the neural head, or use a two-bit counter initially 2 (long at 2–3).
Update toward the winner after observing the target. Share one counter or
index 64 counters by the short table address. Reset each 95-target window.

|Policy|New correct|Lost correct|Net|Accuracy|
|---|---:|---:|---:|---:|
|long|16844|3538|13306|32.373%|
|short|15739|4479|11260|31.792%|
|abstain|15628|2281|13347|32.385%|
|global|16831|3651|13180|32.338%|
|set|16841|3655|13186|32.339%|

Neither trainable selector beats long. Abstention gains only 41 over long.
These and Stage 235 pool 351,690 teacher-forced targets across three head
seeds (116–118) on the same two related text sets. Base correct is 100,548.
Repeated windows across seeds are dependent.

Run `source ../stage34/env.sh && python tournament.py` here.
Run `python summary.py` after Stage 235 to pool both tables.
