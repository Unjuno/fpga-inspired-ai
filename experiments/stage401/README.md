# Stage 401 — Learning worker counts under shifting CPU availability

Run here on Linux with at least four allowed AVX-512 CPUs using the
Stage 397 environment. The process restores the original affinity on exit.

```sh
source ../stage34/env.sh
python online401.py
```

Use head 118 and the first five 64-request Stage 364 blocks. Alternate
caps 4 and 32. Each phase lasts 16 batches. Restrict the caller to the
first k allowed logical CPUs and create new executor threads inheriting
the mask. Warm each arm per phase. The two schedules are 4/1/2/4/2/1 and
1/2/4/2/1/4. Reset histories between schedules. Rotate the six policies
within each batch. Affinity changes simulate availability, not contention
from a competing application. CPU quota was four equivalents.

Bulk decodes all 64 after width-16 prefill. s2 and s4 stripe width-16 groups
over two or four workers. Capacity maps mask size directly to these arms.
Blind keeps estimates per cap. Aware indexes by cap and mask size.
At visits 0, 1 and 2 modulo 16 force bulk, s2 and s4 respectively. Otherwise
take the lowest estimate, ties in that order. Initialize each arm from
its first sample then floor the average of old and new. Only the chosen
call supplies feedback, in whole microseconds saturated to 20 bits.
The outer timer includes updates. Warmups, affinity and executor setup
are excluded. No timed sample saturated.

| Policy | Cumulative elapsed / capacity | Forced calls | Bulk / s2 / s4 |
|---|---:|---:|---|
| Bulk | 1.2123 | 0 | 192 / 0 / 0 |
| s2 | 1.0711 | 0 | 0 / 192 / 0 |
| s4 | 1.0109 | 0 | 0 / 0 / 192 |
| Capacity | 1 | 0 | 64 / 64 / 64 |
| Blind | 1.0625 | 36 | 36 / 87 / 69 |
| Aware | 1.0286 | 36 | 46 / 60 / 86 |

Aware reduced the loss on four CPUs from 22.9% to 8.7% versus capacity.
It still lost overall. Each aware context had only 16 visits per path,
so only initial probes fired. All 1,152 timed outputs matched bulk IDs.
