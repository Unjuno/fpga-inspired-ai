# Stage 2: blind 4+4 XOR LUT structure search

Reproduce on x86-64 with SSSE3, g++ 14.2, Python 3.13, NumPy 2.3.5, scikit-learn 1.8.0. No GPU, FPGA, external data, network, or solver needed. The SIMD C++ code uses signed int8 lanes with a maximum column magnitude of 16; one observation per cell is required. The Python driver fixes BLAS/OpenMP threads and selects n_jobs=1. CPU frequency is not locked. All runtime measurements are wall-clock on this container and are not hardware acceleration benchmarks.

```sh
g++ -std=c++17 -O3 -mssse3 -shared -fPIC exact.cpp -o libexact.so
python run.py | tee run.log
python graph_check.py | tee graph.log
```

32 independently generated target seeds; 5 conditions and 5 nested training budgets per seed = 800 tasks (not 800 independent replicates). Each task holds out all remaining input combinations. XOR targets use balanced random 4-input tables, hidden balanced variable partition. Noise is independent Bernoulli label flips applied only to training labels for scoring against the clean target. Cross-interaction adds AND of one input from each group by XOR. Random balanced target is sampled without replacement with exactly 128 ones. The full truth table is used only to generate labels and calculate post-hoc structural/evaluation metadata, not for search. The oracle is diagnostic, and its partition is not meaningful on random targets. Comparisons: exact fit of random fixed partition, oracle partition, flat LUT with majority fallback, 5NN Hamming, decision tree, 32-tree random forest. No baseline hyperparameter tuning; no claim of superiority over arbitrary ML models. Tied losses are broken by first enumerated partition, first Gray assignment, and zero correlation assigned 0. Bootstrap intervals resample paired target seeds, 5000 replicates; no multiplicity adjustment.

The exact fit enumerates all 35 unordered balanced partitions. For each, fix the first left truth-table bit to 0 (global XOR gauge), enumerate all 32768 left assignments, and optimize right bits analytically via signed column sums. Every fit's prediction errors are checked against the returned optimal error count. 8 independent NumPy exhaustive objective checks and 16,800 no-noise zero-loss graph feasibility cross-checks passed. BFS assigns parity values along edges. A certificate of unique full function in this restricted model class requires all consistent partitions to be connected and agree on the full predicted function. Inconsistent observations can reject the noise-free model class, but cannot distinguish model mismatch from label noise without assumptions. Graph-based predictions can differ from SIMD predictions on disconnected graphs due to different tie-breaks. This is expected.

Outputs: raw.csv (800 runs), results.json (summaries and metadata), graph_checks.json (480 runs), run.log and graph.log. No wall-clock speed claim, physical gate area, real-world dataset evaluation, deep learning baseline or scalability proof. The 32-seed experiment is exploratory; thresholds interpreted afterward are not preregistered.

References: Rai et al., DATE 2021, DOI 10.23919/DATE51398.2021.9473972; Tempia Calvino et al., arXiv:2406.06241.
