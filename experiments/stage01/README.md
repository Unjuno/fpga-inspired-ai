# FPGA/EDA → ML principle screening (36 candidates)

These are independent, CPU-only micro-experiments; not FPGA synthesis, end-to-end neural-network benchmarks, or evidence of novelty. PASS means the specific local criterion in source was met, not that a method improves general ML. Many synthetic teachers were deliberately constructed to have the tested structure. A05 tests parallel-prefix carry computation, not a physical FPGA carry chain. E01/E03/E04/E05/E06 count modeled resources or cycles, not measured hardware performance. D03/D04 count algorithmic operations, not CPU throughput. F01/F03 use SymPy dpll2 rather than Z3; Yosys/ABC are unavailable. No clock frequency, physical energy, or calibrated measurement uncertainty is available. Float64 is the default numerical format except integer/Boolean tests. Fixed-point simulations use int64 accumulators; integer range checks are indicated in source. No backend-specific quantized kernel or ABI is assumed. Metrics are counts, unitless probabilities/errors on synthetic data, or model grid/cycle units.

## Reproduce

Run both scripts from this directory with Python 3.13.5. Package versions are recorded in all_results.json. The scripts set BLAS thread environment variables to 1; no GPU is used.

```sh
python -m pip install numpy sympy scikit-learn
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_remaining.py
```

- validate.py: priority 10, executed in source TESTS order.
- validate_remaining.py: remaining 26, executed in source TESTS order.
- results.json and results_remaining.json: raw output incl. per-seed metrics where available.
- all_results.json: merged results, in execution order, from the delivered run.
- run.log and run_remaining.log: actual stdout summaries.

35 local PASS, 1 local FAIL (B01). Criteria vary by experiment and are encoded in the source. This is exploratory screening, not a preregistered confirmatory experiment. Test-function wall_seconds is incidental and excludes imports; it must not be used as a comparative latency benchmark. Repeated random splits overlap and are not independent population replicates. The C01 sparsity cardinality, A02 XOR combiner and split, A06 selector, and C05 independent heads are supplied assumptions. A01/A03 fit complete truth tables and do not measure generalization. D01 excludes precision metadata/packing. F04 uses one split. Test failure is retained rather than dropping results.
