# Stage 4: incremental Boolean DAG learning and algebraic rescue

## Reproduce

Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, pandas 2.2.3 (paired reporting only). CPU AMD EPYC 9V74 x86-64, requested single computational thread, uncontrolled clock and host load; no FPGA, GPU, or Yosys/ABC. No native ABI dependencies beyond those of installed Python packages. Run from this directory:

```sh
python -u run.py | tee run.log
python check.py
python anf.py
python factor.py
python paired.py
```

## Initial experiment

8-bit binary domain, 256 inputs. Nested training sets 32/64/96/128, common fixed held-out 128. Eight families (five hand-generated structured functions, balanced random function, two structured families with Bernoulli 10% label flips in training pool only), 12 seeds 0–11. Randomized variable permutations and polarities. 384 conditions, 1920 method-results. All models trained on observed labels only; test labels used for evaluation. Not independent across budgets, methods, or paired families.

Circuit search uses five nontrivial binary functions modulo output complement (AND with each of four input polarity combinations, XOR); constants and complemented edges free; each binary gate costs one. This is a 2-input LUT-equivalent logical cost, not physical mapping. Beam width 12, up to 8 gates in seed plus additions. Candidate scoring is training error then live gate count, deterministic first-candidate ties; observation-only signature dedup modulo complement. Such dedup and beam pruning can discard useful intermediates. Search can retain a previous output or change it; removes dead gates when selecting live circuit. Search stops when it fits, not when it proves optimality. Local adds to existing DAG, restart starts from primary inputs, hybrid tries local then restart if local has any training errors and picks better training score. In first stage all three share same initial run. Logical cumulative candidate evaluations count each algorithm as if run separately; candidate generation includes duplicates; excludes initial signal scoring, pruning and other overhead. Actual wall time may be shorter than sum across methods because identical calculations were shared. Candidate counts are not FLOPs or FPGA area. Baselines: default decision tree, 32-tree random forest, untuned.

## Follow-up, chosen after observing initial failure

Fresh seeds 100–111. Fit ANF polynomials over GF(2) with degree cap 1, 2, or 3, with 9, 37, 93 coefficients respectively. Incrementally insert rows into binary row echelon system, compare to a fresh rebuild at each budget. Select lowest degree with any exactly consistent fit, arbitrary free coefficients zero. Rank equal to number of coefficients guarantees uniqueness *within that fixed degree class* for consistent data. If no fit across all three degrees, abstain. No error correction/noisy fitting. Small data can interpolate random/noisy labels with wrong generalization. Compare row XOR counts with cumulative rebuilding (not wall time or beam candidate counts).

Factor selected consistent fits at n=128 using positive/negative Davio and Shannon decomposition, local cost heuristic, structural hashing, free complemented edges, AND and XOR nodes. Constant and identity simplifications and dead-node elimination. Gate count is reachable binary nodes, not globally optimal. Initial flat-ANF count is constructive upper bound with shared sorted monomial prefixes, XOR accumulation. Output function unchanged, tested all 256 rows for each of 60 circuits. All 60 fit within 8 gates; other 36 tasks (random and two noise families) have no consistent degree<=3 polynomial, so no factorization attempted. Matched follow-up re-evaluates original beam on same fresh seeds/splits for 5 clean families n=128, additionally parity n=32; 72 paired comparisons. Early parity factor count is from 5-term XOR-chain cost, not timed factored output; at n=128 exported actual graph.

## Checks and limitations

- Main run independently scalar-evaluates every selected Boolean DAG on all 256 inputs (1152 models).
- `check.py`: exhaustive 3-input <=2 arbitrary binary gates, 152 reachable functions; wide-beam matches optimal training error for all 256 labels, width12 only 244/256; 32 held-out-label flip invariance checks. No optimality guarantee for 8-input search.
- `anf.py`: 1152 incremental vs batch systems agree, 500 independent exhaustive small GF(2) systems verify consistency/solution count, 604 fitted polynomial evaluations checked independently.
- `factor.py`: 60 exported circuits, 15360 input-output checks against polynomial. No guarantee of minimum gate count.
- All choices exploratory; no preregistration, confidence intervals or general hardware performance measurements. Report paired medians/ranges across seeds as descriptive only. No real-data, high-dimensional, arbitrary-function or novelty claims. ANF factorization exploits degree<=3 target structure and requires exponentially growing features if degree scales. Follow-up fresh seeds but same generator families; no independent external dataset. Noisy fitting remains open.

## Files
- `run.py`, `raw.csv`, `run.log`, `environment.json`: main experiment.
- `check.py`, `checks.json`: exhaustive small cases and leakage check.
- `anf.py`, `anf_raw.csv`, `anf_checks.json`: algebraic incremental solver.
- `factor.py`, `factor_raw.csv`, `factor_checks.json`: factoring and exported DAGs.
- `paired.py`, `paired_raw.csv`: same-data matched follow-up.

Background: Mishchenko et al., DAC 2006, DOI 10.1145/1146909.1147048; Solar-Lezama, Program Synthesis by Sketching, 2008. This experiment is not an implementation of ABC or a complete CEGIS verification procedure.
