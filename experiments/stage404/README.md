# Stage 404 — Transferring history between affinity schedules

Run `python prior404.py` here with the Stage 401 environment. Initialize
each arm and context with the lower median of fixed-arm feedback from
path zero. Replay the 96 path-one batches on fixed-arm measurements.
Prompts recur across paths. This tests a different order of CPU availability
with the same model and cap mix.

| Rule | Forced calls | Elapsed seconds | Process CPU seconds |
|---|---:|---:|---:|
| Capacity | 0 | 5.123 | 9.326 |
| Frozen prior | 0 | 5.156 | 9.359 |
| Greedy updates | 0 | 5.165 | 9.358 |
| Refresh | 24 | 5.301 | 8.891 |
| Cold | 18 | 5.308 | 9.147 |

Greedy updates only the chosen arm by half averaging. Refresh additionally
forces a rotating arm every fourth context visit. Cold overwrites each
prior with a forced observation before exploiting. The frozen prior came
closest to capacity on elapsed time. Refresh used less process CPU time
at higher latency. This replay excludes the cost of collecting priors and
does not provide an energy measurement.
