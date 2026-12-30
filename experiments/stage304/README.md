# Stage 304 — Charging the byte permutation

Repeat Stage 303 with original-order bytes at the port. Add a combinational byte permutation selected by the two low beat index bits. The testbench computes expected tags by applying the recorded permutation in Python to original inputs. The rotating selector retains packed tags, so there is no inverse switch on output.

Stage 292 Icarus verification checks 2048 beats and 403 queries over a signed byte sweep and random data. Five cycles per query. Cells and median estimated MHz from three HX8K CT256 routes per mode. Use Stage 200 tools. No physical board or normalization logic.

Mode | Cells | Median MHz
--- | --- | ---
floor4_rank | 341 | 109.43
floor4_match | 354 | 108.19
floor4_shuffle | 354 | 108.19
floorchannel_rank | 324 | 106.1
floorchannel_match | 335 | 108.77
floorchannel_shuffle | 337 | 106.89
nearchannel_rank | 339 | 111.48
nearchannel_match | 335 | 108.19
nearchannel_shuffle | 336 | 104.24
exact_rank | 434 | 108.77
exact_match | 439 | 110.79
exact_shuffle | 443 | 104.54

Floor4 rank grows from 309 to 341 cells, exceeding the 319-cell fixed-order baseline. Floorchannel match grows from 304 to 335, exceeding its 312-cell baseline. A free producer permutation is a consequential assumption.

Run here with Bash.

```bash
source ../stage34/env.sh
for m in floor4_rank floor4_match floor4_shuffle floorchannel_rank floorchannel_match floorchannel_shuffle nearchannel_rank nearchannel_match nearchannel_shuffle exact_rank exact_match exact_shuffle
do
    python crossbar304.py "$m"
done
python crossbar304.py
python ../stage293/summary.py 304
```
