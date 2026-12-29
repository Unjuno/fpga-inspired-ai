# Stage 135 — Include input serialization

Run `python serialize.py` with Stage 134 tools. Load sixteen parallel
signed bytes every eight clocks. Shift the packed register left and
sample each byte's high bit. A bit crossing a byte boundary cannot
reach its neighbor's output before the next load. Check 277 vectors
per design with results sampled 9 + pipe clocks after load. Same route
settings as Stage 134. Entries show LC / median estimated MHz.

| Group | Pack | Pack piped | Down | Down piped |
|---|---:|---:|---:|---:|
|1|241 / 99.8|271 / 121.0|223 / 103.4|252 / 142.9|
|4|211 / 135.0|239 / 175.9|206 / 135.0|237 / 175.9|

The piped four-input pack grows from 89 to 239 cells. At the estimated
clock, one result every eight cycles gives about 22 million dots/s.
Stage 59's sized carry pack uses 535 cells but can accept a new vector
every clock at a median 76.7 MHz. Area savings come with a throughput
cost. No board timing or full-layer performance is inferred.
