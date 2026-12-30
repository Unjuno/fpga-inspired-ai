# Stage 331 — Expanded calibration frontier

Pool the balanced precision masks already evaluated on the same Stage 306 calibration trajectories in Stages 306, 311, 316, 321 and 325. Assert repeated scores agree, retain the first source and zero-based data row, then apply Stage 327 pressure to 18,946 unique masks. Count each tied objective pair once, using stable source order. Search histories favor high calibration scores and do not exhaust the space.

Pressure | Skips | Source stage | Mask
--- | --- | --- | ---
39 | 3505 | 321 | 2754033447
40 | 3507 | 306 | 2745410467
42 | 3514 | 325 | 3768791975
43 | 3517 | 321 | 1101476775
47 | 3518 | 316 | 3366396839
52 | 3520 | 325 | 429859501

The original pressure-49 candidate loses its frontier position. New pressure 43 saves six terms and gains seven calibration skips against it.

```bash
source ../stage34/env.sh
python front331.py
```
