# Stage 393 — Double-buffered prefill and chunk-local refill

Stage 378 now accepts 8–64 requests in paged_chunk. The original paged
entry still passes 64. Use the Stage 392 AVX-512 CPU environment here.

```sh
source ../stage34/env.sh
python stream393.py
```

This regenerates Stages 393 and 394. Each worker uses one PyTorch thread.
All paths prefill groups of 8, 16 or 32 and decode on eight native lanes
per active decoder with Stage 388 pool sizing across the original 64 caps.

- Bulk materializes all prefixes and refills across all 64 requests.
- Serial drains one group before starting the next.
- Pingpong prepares group i+1 on a worker while the caller decodes i.
  Two prefix and hidden slots alternate. A completed future transfers
  ownership. A slot cannot be filled again until its decode returns.
- Dual runs two complete groups concurrently and joins after each pair.
  It needs two sets of key scratch and suffix pools. Each worker writes
  distinct output and trace ranges.

Test Stage 352 blocks 0–1, heads 116 and 118, caps 4 and 32, stop ID 32
at cap 32, and Stage 388 one, uniform and bypass profiles. All 288 runs
matched the Stage 392 width-16 full decode reference in padded IDs and all
incremental normalized hidden FP32 words. This includes partial groups
of live requests and groups with only one-token requests. Timing with
capture enabled is excluded from speed comparisons.
