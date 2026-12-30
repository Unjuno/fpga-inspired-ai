# Stage 380 — Payload savings versus unlimited dense refill

Compare native lane-rotated paged decode against the original Stage 370
eight-lane refill without a suffix cap or page allocator. Use seed 116,
four blocks per profile, one warmup per configuration and five rotations
of all five configurations. Median ratios use 20 matched timing pairs
per cell. Time includes first token heads and subsequent decode. Prefill,
prefix compaction and Python buffer allocation are excluded. All 300
outputs matched and every tick count matched the Stage 374 replay.

| Page / slots | KV payload KiB | Equal | Spread | Stop ID 32 |
|---|---:|---:|---:|---:|
| Dense | 6912 | 1 | 1 | 1 |
| 4 / 128 | 4752 | 1.090 | 1.133 | 1.043 |
| 8 / 128 | 4752 | 1.102 | 1.138 | 1.033 |
| 16 / 128 | 4752 | 1.150 | 1.185 | 1.064 |
| 8 / 256 | 4896 | 1.063 | 1.081 | 1.061 |

Payload counts 64 private prefixes plus the shared suffix or 64 dense
96-position banks, at 1,152 bytes per slot. The 128-slot pool saves 31.25%
of this capacity. This excludes scratch, allocator metadata and other model
state. The harness keeps both controls in memory, so these figures do not
measure process RSS. All paged medians were slower. For spread, doubling
the pool at page size eight reduced overhead from 13.8% to 8.1%.

Run here with the Stage 378 toolchain.

```sh
source ../stage34/env.sh
python cost380.py
python ../stage379/report.py
```
