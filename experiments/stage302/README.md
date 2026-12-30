# Stage 302 — Pairwise LUT cost of mixed precision

Use the Stage 297 pairs circuit on the Stage 301 layouts, with original byte order and full-width ports. Synthesis can eliminate constant fields. Uniform nominal budgets yield 307 to 316 cells. Lane allocation saves eight cells versus uniform near3 but adds four versus uniform floor3. Both floorchannel and nearchannel cost more than their uniform controls.

Stage 292 Icarus verification checks 2048 beats and 403 queries over a signed byte sweep and random data. Five cycles per query. Cells and median estimated MHz from three HX8K CT256 routes per mode. Use Stage 200 tools. No physical board or normalization logic.

Mode | Cells | Median MHz
--- | --- | ---
near3 | 315 | 111.12
nearchannel | 316 | 109.25
nearlane | 307 | 110.27
nearrandom | 312 | 110.11
nearreverse | 310 | 107.94
floor3 | 309 | 102.97
floorchannel | 312 | 109.52
floorlane | 313 | 110.79
floorrandom | 316 | 110.79
floorreverse | 312 | 110.11

Run here with Bash.

```bash
source ../stage34/env.sh
for m in near3 nearchannel nearlane nearrandom nearreverse floor3 floorchannel floorlane floorrandom floorreverse
do
    python route_mix.py "$m"
done
python route_mix.py
python ../stage293/summary.py 302
```
