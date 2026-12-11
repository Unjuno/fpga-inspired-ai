# FPGA–ML Stage 6: fixed-point and direct output bitplane learning

Run in a Python 3.13 environment with numpy 2.3.5, pandas, scikit-learn 1.8.0, scipy, threadpoolctl and GCC (x86-64-v3 build; use a compatible -march flag if needed).

```sh
g++ -std=c++17 -O3 -march=x86-64-v3 -shared -fPIC decoder/decoder.cpp -o decoder/decoder.so
python fixed.py
python bitplanes.py
python checks.py
```

## Protocol
- Digits and Diabetes: 12 reproducible splits, 50/25/25 train/validation/test. All feature min/max and model coefficients fitted on training only. Clip normalized inputs to [0,1]. Float reference uses the same clipped normalized inputs. Fixed-point inputs use unsigned quantization, weights signed symmetric quantization (no nonzero zero point), shared scales, round-to-nearest ties-to-even, int64 bias/accumulator. Precision selection minimizes input-bit times weight-bit proxy, subject to validation accuracy drop <=1 percentage point (Digits) or RMSE increase <=2% (Diabetes). No test-based selection. Fixed point is post-training quantization; no QAT or per-channel bit width training. Weight payload excludes scales, bias and metadata. Tables count each scalar lookup per output, bit-packed signed table payload, not Python bytes or FPGA LUT usage. Serial early stop uses exact pairwise class lower bounds, strict inequality and NumPy argmax at full precision; regression returns midpoint of possible score range with integer tolerance floor(eps*training target std/scale). Regression bound with these assumptions is independent of sample after a fixed number of bitplanes. Bound checking and lookup/address overhead not included in bitplane count.
- Synthetic: 8 input bits encode two 4-bit coordinates. Two families: each of six output bits is a random sparse quadratic GF(2) function (logic); smooth real polynomial quantized to 6 bits (smooth). 12 seeds; 128 or 192 unique training points and fixed disjoint 64-point test subset. Independent per-bit flips (p=0.1), additive Gaussian perturbation (SD=2 code units, round and clip), or clean. RM decoder is the prior Stage 5 heuristic projection/aggregation, not exact maximum likelihood. Binary classifiers use polynomial real features; ridge uses the same polynomial features; random forest uses the original two coordinates. All metrics against clean quantized ground truth. RMSE in 6-bit code units. No continuous-domain interpolation claim. Note per-bit flip probability is not sample-level corruption probability.
- Real output bitplane regression: Diabetes same splits; 6-bit output target encoding from training range; six logistic heads, soft expectation or hard threshold. Ordinal soft baseline has 63 heads; Ridge and random forest train on unquantized targets. This is a separate experiment from RM decoder, which is not applied to Diabetes. Repeated splits overlap; uncertainty ranges are descriptive, not independent-sample CIs.
- Checks: compare exact pairwise lower bound with brute-force low-bit completions; exhaustively compare early classification and DA with integer reference on 100 small random models.

## Outputs
- fixed_raw.csv, early_raw.csv, da_raw.csv: 216 quantization comparisons, 144 early stopping results, 144 DA results. fixed_meta.json includes threadpool configuration and number of sample-level equality/bound checks. 
- synthetic_raw.csv: 144 conditions, 720 method rows; real_output_raw.csv: 72 method rows. bitplanes_meta.json contains run times.
- checks.json: independent exhaustive checks. Logs provide execution traces.
- The decoder folder contains prior-stage source dependency; rebuild binary locally. 

These are exploratory synthetic and small public dataset tests, not an FPGA timing/energy benchmark. No measured inference latency superiority, physical synthesis, deep network validation, or novelty claim. Target tolerance and candidate sets were chosen for this experiment; no preregistered confirmatory test.
