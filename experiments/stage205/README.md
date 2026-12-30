# Stage 205 — Align two setup writes for 48-bit storage

Use Stage 202 tools with `source ../stage34/env.sh`. Run
`for b in svd direct; do for m in high15 high15_packed; do python bundle.py "$b" "$m"; done; done`
then `python bundle.py`. Compare identical conservative 15-bit
threshold decisions. Delay the 33-bit aligned projection two clocks
to coincide with its accumulated threshold. Write both to one
48-bit word and read them together during scoring.

| Bank | Storage | LC | RAM | Median MHz | Text µs | Negated µs |
|---|---|---:|---:|---:|---:|---:|
|SVD|Separate|1341|16|77.51|56.55|75.03|
|SVD|Packed|1374|14|74.68|58.70|77.88|
|Direct|Separate|1339|16|77.60|72.21|75.91|
|Direct|Packed|1370|14|74.33|75.39|79.25|

Both versions passed Stage 202 simulation with identical cycle counts
and 14,772 SVD or 16,680 direct rejections. Packing saves two RAM
blocks at the cost of 33 or 31 additional cells and a lower median
frequency. Packed screening matches the full scan's 14 RAM blocks
and remains faster on these text samples. A combined head and bank
would still need projection generation and a base-score interface.
The estimates cover only the Stage 202 scan with ideal input delivery.
