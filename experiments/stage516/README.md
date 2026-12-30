# Stage 516 — Can a second writer hide a full read ring?

Run `python model516.py`. Keep Stage 512 sticky compute arbitration, two equal rings and one shared request port. Replace the common dispatcher with one descriptor register per saturated source. Both can grant together and each refills one cycle after its fourth word fires. A refused request locks the source, address and ticket until acceptance. A same-cycle pop frees space. Associate delay and refusal count with the original word address and break response ties by issue order. This specifies a synthetic memory, with no bank or burst penalties.

Strict keeps priority through four words even when full. Bypass skips full rings and retains the latest accepted writer until its fourth word or another skip. Round alternates after each accepted word when possible. Empty chooses lower pre-edge occupancy among eligible rings with round ties.

Median cycles over seeds 41–44 for 64 jobs follow. Fast and fixed take 1032 and 1043 throughout. Blocked counts idle compute opportunities with buffered data. Full stalls count cycles with a pending descriptor but no offered request. Changed counts displaced global output positions. Each stream must retire in order.

| Words | Policy | Jitter | Tail |
|---:|---|---:|---:|
|8|Strict|1050.5|1384.5|
|8|Bypass|1050.5|1166|
|8|Round|1049|1158.5|
|8|Empty|1049|1158.5|
|16|Strict|1050.5|1083.5|
|16|Bypass|1050.5|1059|
|16|Round|1049|1059|
|16|Empty|1049|1069|

Skipping a blocked writer saves most cycles at depth eight. Extra occupancy comparison gives no further median gain here.
