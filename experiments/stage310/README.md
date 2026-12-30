# Stage 310 — Source sensitivity of lane allocation

Run `python paired.py` here using NumPy and Stage 307 raw results. Resample 13 source stages with replacement 20,000 times using seed 310. Keep all windows and heads together per stage and compute pooled differences. Positive values favor lane. The CSV includes percentage point gains and scoring words saved per position.

Control | Reference gain and 95% interval | Greedy | Full3
--- | --- | --- | ---
start | 0.337 [0.165, 0.515] | 0.490 [0.367, 0.617] | 0.120 [0.052, 0.195]
floor4 | 0.084 [−0.086, 0.275] | 0.071 [−0.041, 0.182] | −0.029 [−0.082, 0.033]

Each interval against start lies above zero. Every interval against floor4 spans zero. Lane was highlighted after seeing Stage 307 totals. These exploratory percentile intervals omit selection effects and multiple-comparison adjustments. Repeated templates limit independence.
