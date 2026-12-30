# Stage 300 — Paired source bootstrap

Run `python paired.py` here with NumPy and the Stage 298 table. Sample 12 source stages with replacement 20,000 times using seed 300. Keep README, Python, all windows and all three heads together within each stage. Recompute ratios after pooling sampled positions. Positive values favor floor4. The table records skip percentage point gains and scoring words saved per position against four controls. Intervals use percentile endpoints.

Floor4 against exact byte medians

Mode | Gain (pp) | Central 95% (pp) | Positive stages | Words saved per position
--- | --- | --- | --- | ---
Reference | 0.139 | −0.015 to 0.319 | 7/12 | 4.15
Greedy | 0.443 | 0.287 to 0.624 | 12/12 | 12.54
Full3 | 0.223 | 0.117 to 0.346 | 10/12 | 6.84

The reference interval includes zero. Greedy gains appear in every source stage. Only twelve clusters are available and adjacent experiments share templates. Treat intervals as exploratory sensitivity to source mix. There is no adjustment for multiple comparisons. The scoring proxy excludes selector and transport costs.
