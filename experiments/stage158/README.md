# Stage 158 — Fuse table lookup and reduction

Run `source ../stage34/env.sh && python bench.py` with g++ (14.2 here).
Use the Stage 156 inputs and centers, prepack one byte per assignment
and transpose the centers. The C++ kernel computes 24 tables per token
and immediately sums indexed values into an output, avoiding the large
gather intermediate. K=16 takes 48 KiB for indices plus 6 KiB centers.
A fixed 24 KiB scratch array is separate. GEMM and fused reuse output
buffers. PyTorch lookup includes allocation. Record 31 randomized rounds
after five warmups on one Xeon Platinum 8573C thread. Other jobs could
contend. All outputs checked against reconstructed GEMM within tolerance.

| K=16 batch | GEMM µs | Fused µs | Eager lookup µs |
|---:|---:|---:|---:|
|1|16.8|28.1|70.1|
|8|73.8|210.5|436.4|
|64|250.0|1733.8|3514.1|
|256|855.9|7064.9|29204.8|

Fusion beats eager lookup but trails GEMM in all 12 median comparisons.
This measures CPU projection only. No speed claim follows for FPGA.
