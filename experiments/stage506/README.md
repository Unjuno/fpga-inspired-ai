# Stage 506 — Bound and restore output order

Run `python ordered506.py` with the Stage 504 environment. Use four job slots (16 memory tickets), skip scheduling and 2, 4 or 8 output credits. Allocate one sequence number and credit per dispatched job. Keep the sequence with its slot until the final beat launches. An expected result bypasses storage. Save early completions by sequence number and drain one in order per cycle to an always-ready consumer. A retiring credit may be reused immediately.

Replay head 116 on each of four seeds for jitter and tail. All 24 RTL simulations passed ordered tag and exact output checks along with memory and engine timing. Peak refers to early completions waiting after delivery. Credits also cover unfinished work, so a peak of four early results does not imply four credits suffice.

| Credits | Jitter median cycles | Tail median cycles |
|---|---:|---:|
|2|1619.5|1916|
|4|1062.5|1256|
|8|1062.5|1082.5|

Eight credits reproduce the unbounded model's cycle counts in this sample. Two can leave half the input slots unusable.
