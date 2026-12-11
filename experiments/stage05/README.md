# FPGA–ML Stage 5: error-correcting Boolean function learning
Exploratory synthetic CPU-only experiments. No FPGA hardware measurements, no claims of new decoding theory or general superiority. The inputs are unique Boolean patterns; test sets are withheld. The noise is independent Bernoulli flips per observed input unless otherwise stated. Shared seeds/noise masks across several conditions create paired observations, not independent replicates. Model-class assumptions and uniform bit-flip model are intentionally favorable to GF(2) methods. Full truth is used only for evaluation. Small exact experiment uses all observations when n=32, so that case tests error correction rather than holdout accuracy.

## Reproduction
Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.0, pandas, threadpoolctl, GCC 14.2.0, Linux x86_64. Native compiler target x86-64-v3 (requires AVX2 etc.), C++17 and C ABI via ctypes. NumPy bitwise_count requires NumPy 2.x. CPU AMD EPYC 9V74 virtualized. Clock not measured; thread environment variables set to 1, but meta.json reports NumPy's BLAS pool 5 and SciPy/OpenMP 1; not strictly single-thread controlled. C++ decoder is serial. Timings are exploratory single-run per condition, not a throughput benchmark.

```
g++ -std=c++17 -O3 -march=x86-64-v3 -shared -fPIC decoder.cpp -o decoder.so
python experiment.py
python projection.py
python circuit_check.py
```

## Methods and outputs
- `experiment.py`: exact enumerated 5-input quadratic RM code (1,344 conditions), 8-input family experiments (960 conditions, 10 methods). `exact_small.csv`, `raw.csv`, `meta.json`, `run.log`. Exact full-code minimum distance is enumerated (8). Ties broken by lowest coefficient index. The affine model enumerates all 512 coefficients. ISD uses random rank bases, 128 or 1024 trials (not exact ML). Coordinate-face majority uses parity of four observed labels, then fits affine residual. Combined chooses minimum observed error among candidates. Selected uses a fixed two-part score with degree-dependent coefficient bits and log2 binomial(n,e), restricted to errors <= n/2, ignoring model-type and error-count bits common to both classes. This does not imply an optimal MDL selector beyond this candidate set. Baselines: decision tree, forest 32 trees, logistic regression with degree-two real monomial features. Accuracy on clean fixed test of 64 patterns, complete recovery on all 256.
- `projection.py`: fresh independent seed range (32 dense quadratic targets), 384 conditions, four methods. RPA-inspired soft projection/aggregation, not a faithful implementation or new decoding result. Zero reliability for missing coordinates, fixed +/-1 for observed labels, 5 iterations, WHT to decode projected affine functions; normalize aggregated reliability and extract valid degree <=2 candidates. Choose candidates by observed error. Compare 1024 and 8192 ISD rounds and their 8192+projection hybrid. No true corruption probability supplied to decoder. WHT checked against direct correlation. `projection_raw.csv`, `projection.log`.
- `circuit_check.py`: uses copies of Stage 4 factorization (`synthesis/`); 64 models from two conditions (including incorrect models), independently evaluates exported DAG on all 256 inputs. Complemented literals and constants free, AND/XOR unit cost, not physical FPGA LUT counts. Structured noise counterexample: flipping a quadratic monomial changes the target to a different in-class function, perfectly fits corrupted observed data; 32 cases. `circuits.csv`, `structured_noise.csv`, `circuit_checks.json`, `circuit.log`.

## Limitations
ISD and projection are heuristic, not guaranteed minimum-error decoders in large setting. Noise ratios are Bernoulli probabilities, realized counts vary. The projected decoder is engineered after base experiments, tested on fresh seeds but the same family. Degree-3 targets deliberately excluded from model class; no real datasets, adversarial robustness, energy, latency or hardware resources measured. The formal equivalence of circuit synthesis preserves the learned function, not necessarily the true function. No preregistration. No combined metrological uncertainty estimate; Wilson intervals describe only binomial sampling of seeds under this synthetic protocol.

## References
- E. Prange (1962), The use of information sets in decoding cyclic codes, DOI 10.1109/TIT.1962.1057777.
- M. Ye and E. Abbe (2020), Recursive Projection-Aggregation Decoding of Reed-Muller Codes, DOI 10.1109/TIT.2020.2977917, arXiv:1902.01470.
- R. Saptharishi, A. Shpilka, B. L. Volk (2017), Efficiently Decoding Reed-Muller Codes From Random Errors.
