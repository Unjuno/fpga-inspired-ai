# Stage 328 — Routed wire counts by pressure

Take both Stage 327 frontier representatives, original start 0, original first skip maximum 329 and the first ID at each observed pressure, deduplicated. This gives 20 designs. Use Stage 297 pairs with original byte order. Stage 292 Icarus verification covers 2048 beats and 403 queries per mode. Five cycles per query.

For each of three HX8K CT256 nextpnr seeds, write the routed JSON. Count distinct wire names across nonblank ROUTING attributes, taking the first entry of every wire, pip, strength triple. Counts cover the entire selector including IO. They measure occupied routing resources, without weighting physical length or identifying local congestion. No board measurements. See Stage 330 for aggregates.

Run here with Stage 200 tools.

```bash
source ../stage34/env.sh
for m in $(python -c 'from wires328 import sample; print(*sample())')
do
    python wires328.py "$m"
done
python wires328.py
```
