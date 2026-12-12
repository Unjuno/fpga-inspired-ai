# Stage 19 — Tiled streaming GQA decode

## Result: workspace PASS, primary speed FAIL

Independent synthetic attention microbenchmark, not an LLM benchmark. Protocol and exact source were committed before timing (fc1ea169d7b03432c04bf223bba41bb44b7d93c9). Same AVX2/FMA dot and value accumulation across routes; two query heads share each KV read. Tile=0 is the full two-pass reference; tiled variants keep local scores and stable running softmax state. Both FP32 and actual packed INT4 with FP32 per-row scales. Online softmax and attention tiling are established methods, not novel inventions.

Primary condition D=128, T=4096, B=4, 2 KV groups, 2 query heads per group, packed INT4, tile=64. Across seeds 1901–1903: median latency 1.571130 ms vs 1.561106 ms baseline; paired time reduction -0.642109%, range -0.807246% to -0.428828%; 0/3 improved. FAIL for predeclared >=5% median and all-positive criterion. Score scratch per serial KV group 32768 -> 512 bytes (98.4375% reduction), excluding fixed state, output and caches; not RSS. Secondary tile=256 gave +3.325821% median, range 2.955591–4.084636%, 3/3 improved, still below 5%. FP32 tile=64 primary shape: -3.525239% median. Small tiles add rescale/reduction overhead. This does not reject tiled attention on other CPUs, GPUs or actual FPGAs.

2880 timing rows and 288 audit rows (unique keys). Maximum absolute route-vs-double-reference error 7.466819601e-6, normal queries 3.785169641e-7, stress queries 7.466819601e-6; all below 1e-4. Double reference uses actual decoded quantized inputs. INT4-vs-FP32 reference difference is separate: maximum 0.157581769 normal and 3.383936035 stress (query multiplied by 15); these are absolute synthetic output differences, not language-model NLL. No model-quality claim. Quantization payload for D=128: 64+4 bytes per K/V row vs 512 bytes (86.71875% reduction including scale). Cache construction is outside timed region; append/write path, process RSS, bandwidth, energy, actual FPGA and GPU not measured.

## Reproduce

Run inside this directory on an AVX2/FMA CPU:

```sh
g++ -std=c++17 -O3 -mavx2 -mfma bench.cpp -o bench
taskset -c 0 ./bench  # replace 0 with one permitted CPU if needed
python summarize.py
```

AMD EPYC 9V74, one pinned core (CPU 0), uncontrolled clock, g++ 14.2.0, Linux 6.18.64. Three seeds, 20 randomized timed repetitions, 3 warmups. No fast-math. Timing and audit CSVs and paired/summary CSVs imported byte-for-byte (Git blob SHA verified before commit). No independent second-machine reproduction or confidence interval; timing rounds are not independent seeds. Source hash f9767b58eb94780df7bebb43a6d04bf0fdc4708b.

Next: test scale folding/quantized append fusion, and actual decoder output quality before making end-to-end latency claims; compare memory-layout/tiling and resource-sharing independently. Retain negative results.
