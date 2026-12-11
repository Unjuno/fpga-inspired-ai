# Stage 3 — Exact learning of LUT operator and wiring

## Reproduce

```sh
g++ -std=c++17 -O3 -msse4.1 -shared -fPIC rectangle.cpp xor.cpp -o libfit.so
python -u run.py | tee run.log
python -u certificate.py | tee certificate.log
```

Tested with Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, GCC 14.2.0, x86-64 SSE4.1 and SSSE3, AMD EPYC 9V74, one requested computational thread. Native C++ C ABI with ctypes; no GPU or FPGA. Int8 SIMD column sums are safe because there is at most one observation per matrix cell, with magnitude at most 16. CPU clocks and host load are uncontrolled. Wall times are not hardware acceleration benchmarks.

## Design

24 target seeds, 11 conditions, 5 nested sample budgets (32,48,64,96,128), 1320 tasks, not 1320 independent replicates. Inputs are 8-bit vectors (256). Target families: XOR, AND, OR on two balanced random 4-input tables with hidden disjoint partition; MUX with hidden selector, 3/4-input tables on disjoint remaining variables; single balanced 4-input LUT. Additional 10% Bernoulli label flips for four gate families, one cross interaction added to XOR, and a balanced random truth table. Evaluation uses the remaining input vectors and clean labels. Full truth table fits are evaluation metadata only and never used for selection. Fixed first-candidate/Gray order and zero-table ties. Baselines: XOR-only exact learner, ERM over all classes (ties favor fewer description bits), 32-tree random forest (untuned), majority, flat LUT with majority fallback, oracle family (not oracle wiring). AND/NOR and OR/NAND are paired by inversion of LUT outputs; XOR/XNOR are paired by inversion of one LUT. MUX is restricted to a single raw selector; no shared/overlapping input sets, multi-level gates, or arbitrary routing.

736 wiring/class candidates: constant 1, unary 70, XOR 35, AND 35, OR 35, MUX 560. C++ minimizes the exact observed errors for XOR and AND by enumerating the left table and optimizing each right bit independently; OR by complementing labels and outputs; other classes by per-cell majority. Can stop candidate enumeration after zero errors (lower bound). Objective checked against independent NumPy enumeration and Python per-cell counts in 26 cases; every fitted candidate's reported errors checked against predictions. MDL idealized two-part length: model bits plus log2 binomial(n,e), plus common log2(n+1) term omitted. Model bits: 3 class tag + candidate index (0/7/6/6/6/10 bits) + tables (1/16/31/32/32/24 bits). XOR uses global complement gauge. This is a chosen fixed code, not a minimum possible encoding or physical resource measurement. The ideal residual length is monotone for e<=floor(n/2), and each class can realize constant labels, so within-class ERM minimizes this MDL objective. Empirical bootstrap intervals are paired by seed, 5000 samples, no multiplicity correction.

## Exact possible-label certificate

Under noiseless labels and assuming the true function is in the restricted class, union the possible labels across every consistent shape and all possible table values. For XOR, use parity BFS with connected components. For AND, observed 1 edges force both endpoint table bits to 1; any observed 0 edge between forced endpoints makes the shape inconsistent. A queried pair can output 1 iff adding both its endpoints to the forced sets creates no negative edge between forced endpoints; 0 is possible iff its endpoints are not both forced. OR uses complemented labels and results. For unary/MUX, each cell is unconstrained or fixed by its observed labels. Constant is checked directly. If no model is consistent, reject the noise-free restricted model class; if both labels possible, abstain; if one label possible, it is guaranteed conditional on realizability/noiselessness. This is not a guarantee on out-of-class/noisy targets; early out-of-class agreement can be wrong. Certificate validated with 400 independent small matrix exhaustive comparisons and 28 full-class consistency checks; 840 clean tasks. Certificate uses only training inputs and labels, with clean full target for evaluation. Uniqueness means same complete function, not unique internal wiring.

## Files
- `run.py`, `rectangle.cpp`, `xor.cpp`: exact learner, synthetic experiment, comparison and objective verification.
- `raw.csv`, `results.json`, `representability.json`, `run.log`: raw results, metadata, summaries, full-target representability diagnostics.
- `certificate.py`, `certificate.json`, `certificate.log`: exact possible-label verification and results.

No real-data validation, hardware costs, performance superiority on arbitrary ML, or novelty claim. Exploratory design and thresholds chosen by the assistant. Literature: Rai et al., DATE 2021 DOI 10.23919/DATE51398.2021.9473972; Rissanen, Automatica 1978 DOI 10.1016/0005-1098(78)90005-5.
