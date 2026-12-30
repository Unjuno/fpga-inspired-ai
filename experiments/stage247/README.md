# 247 — Serial clearing of prompt RAM

Use Stage 246 with SERIAL enabled. After the first included ID, pause
starts for one clock per row, clearing both memories in parallel. A zero
recent count marks an empty entry. Every real count starts at one and
saturates at three. The valid vectors synthesize away. The two-clock
query protocol then resumes. Run the same reference suffix test.

```sh
source ../stage34/env.sh
for m in add 5 6 7 8; do python scrub.py "$m"; done
python scrub.py
```

Both layouts match the software reference. Each uses seven RAM blocks.
Logic cells and median MHz below are from three unconstrained HX8K
CT256 routes per design. The automatically placed pins and standalone
cache timing limit extrapolation to an integrated head.

|Map|Hits / 61085|Mask cells|Serial cells|Mask MHz|Serial MHz|Clear clocks|
|---|---:|---:|---:|---:|---:|---:|
|add|14224|830|500|92.35|94.55|64|
|5|13226|710|518|92.77|93.99|32|
|6|15065|832|513|84.01|97.66|64|
|7|15851|1191|509|74.43|98.13|128|
|8|16332|1715|505|70.88|99.70|256|

At 256 rows serial clear saves 1,210 cells and costs more clocks than
the 188 lookup clocks needed to prefill and generate one suffix. Its
relative overhead depends strongly on the downstream scan schedule.
