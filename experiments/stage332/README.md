# Stage 332 — Route the expanded frontier

Run the Stage 328 measurement flow for all six Stage 331 masks, identifying each by pressure. Use the Stage 200 tools. The Stage 292 signed-byte sweep and random checks cover 2048 beats and 403 queries per mask. Five cycles per query. Report whole-selector cells, median distinct routed wire names and median estimated MHz across three HX8K CT256 seeds. No board timing or upstream gathering.

Pressure | Cells | Wires | MHz
--- | --- | --- | ---
39 | 311 | 2786 | 108.19
40 | 310 | 2694 | 110.79
42 | 312 | 2752 | 110.79
43 | 309 | 2757 | 105.24
47 | 314 | 2839 | 108.10
52 | 314 | 2908 | 110.79

Pressure 40 reproduces Stage 328 ID 270 on every route. Pressure 39 uses 92 more wires despite its lower proxy. Pressure 43 minimizes cells but has the lowest estimated frequency.

```bash
source ../stage34/env.sh
for m in 39 40 42 43 47 52
do
    python route332.py "$m"
done
python route332.py
```
