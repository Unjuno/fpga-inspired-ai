# Stage 390 — Resident memory high-water marks for KV policies

On Linux in the Stage 381 environment run `source ../stage34/env.sh`
then `python memory390.py`. Fork a fresh child per policy and case from a
single-threaded parent holding the model, native library and corpus. Read
VmRSS and VmHWM in KiB from /proc/self/status before inference, after
prefill and after decode. Serialize outputs after the last reading. Test
head 116 on four Stage 352 blocks and five mixed-cap profiles without stops.
All 80 padded outputs matched dense refill.

| Policy | Median peak KiB | Median peak minus starting RSS KiB |
|---|---:|---:|
| Dense | 208680 | 43360 |
| Dense then pack, 128 suffix slots | 208680 | 43360 |
| Scratch, 256 slots | 205292 | 39972 |
| Scratch, top eight | 205292 | 39972 |

All 80 peaks had already been reached by the end of prefill. Reducing
suffix capacity had no measured peak benefit. RSS includes shared mappings,
allocator behavior and runtime workspaces. These cold child readings do
not isolate tensor memory or predict long-running service RSS.
