# Stage 372 — Token-triggered termination and oracle ordering

Run the Stage 371 commands in stage371. Same prompts, timing and aggregation.
Fixed and refill see only a cap of 32 and stop immediately after emitting
the specified ID, including at tick zero. Sorted and longest get realized
lengths from a separate full decode. They are offline comparisons unavailable
to the online scheduler. All 384 runs matched full greedy streams truncated
at the first matching ID inclusive, or at the cap if absent.

| Stop ID | Lanes | Fixed utilization | Refill utilization | Refill speedup | Oracle sorted | Oracle longest |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 4 | 93.1% | 98.0% | 1.017 | 1.033 | 1.017 |
| 10 | 8 | 90.2% | 94.4% | 1.020 | 1.008 | 1.017 |
| 32 | 4 | 47.2% | 92.2% | 1.294 | 1.274 | 1.348 |
| 32 | 8 | 36.0% | 75.0% | 1.364 | 1.363 | 1.541 |
| 46 | 4 | 100% | 100% | 0.997 | 0.985 | 1.020 |
| 46 | 8 | 100% | 100% | 0.999 | 0.975 | 0.989 |

ID 32 exposed substantial idle capacity. ID 46 left none to recover.
These are stress tests of stopping criteria on repository text. Production
end-of-sequence frequencies and request latency remain unmeasured.
