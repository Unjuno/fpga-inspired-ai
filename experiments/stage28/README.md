# Stage 28 — Width scaling and timing sensitivity

Primary wall-time criterion FAIL; quality and saved storage constraints PASS at both widths. Preregistered in e5501d92502418455f49a5cff7caf78c01c22bcd; import-only fix before any measurements in 15ac02cfda246f2122e54390457d83dffdef95c1 (original failure logs retained). Executed bench blob ed8854999533cb326d4cfe26ab6edbee93756984. All registered dependencies matched. Four seeds per width (2801–2804), 1,389,888/2,831,328 params, 40 adaptation trials, 4,636 optimizer steps including 140 initial steps per seed. B4 T64 FP32 AMD EPYC 9V74, Python 3.13.5, PyTorch 2.10.0+cpu, g++14.2, four concurrent workers on CPUs0–3, one thread per worker, uncontrolled clocks. Same corpus manifest as Stage27, independent initialization but not independent corpus. All eight exit codes zero.

| Width | Mode | Median paired adaptation time reduction | Median NLL delta | Saved storage reduction |
|---|---|---:|---:|---:|
|192|001|18.95%|-0.000051|0%|
|192|100|19.76%|+0.004794|8.19%|
|192|101|14.56%|+0.004232|8.19%|
|192|short|32.17%|+0.012284|0%|
|288|001|-32.95%|+0.000333|0%|
|288|100|13.81%|+0.020534|8.77%|
|288|101|-6.37%|+0.011865|8.77%|
|288|short|1.07%|+0.016149|0%|

Positive time reduction means faster. 101: width192 range -41.27 to +56.06%, 3/4 faster; max NLL delta +0.032863. Width288 range -48.24 to +34.82%, 2/4 faster; max NLL delta +0.042607. Both joint FAIL. Pretraining-inclusive reductions 5.17% and -2.22%. Linear MAC savings 10.62% and 11.73%, short-vs-gated MAC mismatch -0.550%/-0.562%. 101 vs short time reduction -18.82%/-3.20%, median NLL delta +0.000715/-0.003919; no matched-budget speed superiority. Gating-only max NLL increase +0.054449 at width288. Same-gating 101 vs 100 maximum absolute NLL delta 0.001198/0.023423. Largest same-gate parameter max-absolute difference 0.065355. Floating point optimizer differences accumulate; not bit-exact training. Active gradient relative error 0; actual FFN GEMM count 6 vs 4; optimizer FP64-reference audit max absolute weight error 2.255e-6, relative L2 first-moment error 7.132e-6; frozen optimizer state unchanged. Saved storage is nonparameter backing storage saved for backward, not allocator peak.

## Separate timing diagnostic

Protocol registered before diagnostic measurements (after full-run outcome), commit 923ad7a77ae0b0a4c5732a411c870217d262aaae. Single worker CPU0, one thread, no concurrent training workers, same shapes and corpus, three fresh seeds per width (2851–2853), paired random initialization, three warmups and twelve interleaved measured steps per mode; 288 measured and 72 warmup steps. No quality inference; does not replace primary FAIL.

| Width | Comparison | Median paired step reduction | Range | Faster seeds |
|---|---|---:|---:|---:|
|192|001 vs 000|0.35%|-10.98 to 10.76%|2/3|
|192|100 vs 000|10.71%|8.86 to 24.63%|3/3|
|192|101 vs 000|11.06%|3.58 to 19.62%|3/3|
|192|101 vs 100|-5.79%|-6.64 to 0.39%|1/3|
|288|001 vs 000|1.71%|-11.95 to 12.33%|2/3|
|288|100 vs 000|12.12%|6.37 to 15.74%|3/3|
|288|101 vs 000|8.21%|4.33 to 12.23%|3/3|
|288|101 vs 100|-4.17%|-4.45 to -2.19%|0/3|

At width288, adding streaming to gating reduces measured optimizer time by median17.07%, but slows whole step. Timing variability and rounded arithmetic differences require additional validation. No physical FPGA, GPU, power, bandwidth, peak memory, long-term convergence, or statistical superiority claim. Total 4,996 optimizer steps across main and diagnostic.

Reproduction: build Stage25 stream.cpp with -std=c++17 -O3 -mavx2 -mfma -fno-math-errno -ffp-contract=off -shared -fPIC to Stage25 stream.so. For each width (192/288) run bench.py WIDTH SEED for seeds2801–2804 with one pinned CPU each, 4 workers per wave. Then run diagnostic.py on one pinned core alone. Four CSV files are exact original exports; all raw seed JSON, diagnostic JSON, logs and scripts were verified in the local 53-file archive SHA256 bc390d39ad64fd32a89d80df03254035637d1a465edd40e43ce9472df71de545 (Git blob e52a6a313daae3764bbee3c483d488dd975750c4). Full raw archive not yet mirrored at this commit. Next: repeat full runs sequentially/interleaved and evaluate independent data and pretrained architectures.
