# Stage 182 — Split the last ROM page across logic and block RAM

Run `source ../stage34/env.sh && python spill.py` with Stage 180 tools.
Seed 118 has 1,111 prefixes and 9,825 program words. The ordinary
mapping needs 33 of 32 HX8K RAM blocks at packing (overflow.csv).
Keep 9,216 words in block RAM and vary how many low bits of the last
609 words stay there. Implement the remaining bits as logic.

| Tail RAM bits | RAM | LC | Median MHz | Estimated µs |
|---|---:|---:|---:|---:|
|8|32|1372|67.10|152.2|
|0|30|1926|63.12|161.8|

All three variants passed Stage 180 simulation including a full tie.
Moving four bits to logic suffices. Moving all twelve frees two more
blocks for 554 additional cells. Estimates use 10,214 cycles including
product loads and three unconstrained placement seeds per fitting design.
Product generation and board timing remain outside this measurement.
