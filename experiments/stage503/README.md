# Stage 503 — Let independent four-word jobs pass delayed reads

Run `python jobs503.py` with NumPy. Use Stage 497 delay draws, four seeds, earliest-due returns, one response port and 64 independent jobs from alternating flows. Allocate whole groups of four tickets at dispatch. A group slot is released only after the fourth beat enters the folded engine. The next descriptor cannot claim a slot released on that same edge. This differs from Stage 497 per-word reuse, so include its earlier baseline separately. Once started a job cannot be preempted.

* Stream starts the oldest job as soon as its first beat arrives.
* Complete requires all four beats of the oldest job.
* Skip chooses the oldest fully returned job across slots.
* Hybrid uses skip when possible, otherwise starts the oldest job if its first beat is ready.

Model one ordered output per clock with dispatch-order bypass and unlimited credits for this batch. Peak counts completed results waiting after retirement. Changed counts output positions differing from dispatch order before restoration. Bypass counts jobs launched ahead of an older live group. Blocked counts engine-ready cycles with some buffered data but no launchable beat.

| Words | Policy | Jitter median cycles | Tail median cycles |
|---|---|---:|---:|
|8|Stream|1187.5|1673.5|
|8|Complete|1381|1763.5|
|8|Skip|1381|1489.5|
|8|Hybrid|1187.5|1576.5|
|16|Stream|1052|1189|
|16|Complete|1062.5|1253|
|16|Skip|1062.5|1082.5|
|16|Hybrid|1052|1084|

Against per-word Stage 497 tail cycles (1453.5 and 1098), skip loses at eight words and gains only 15.5 cycles at sixteen. Waiting for full groups costs cycles under jitter. The largest observed backlog for skip was four results.
