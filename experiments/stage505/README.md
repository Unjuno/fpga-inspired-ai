# Stage 505 — Price oldest-ready selection after placement

Run `python price505.py`. Route the tagged output variant of Stage 504 for head 116 on HX8K CT256 seeds 4–6 with automatic pins. All use two RAMs. Estimate tail time from Stage 503 median cycles and median internal MHz. These traces have no extra final drain beyond the last raw completion. The table excludes output reordering hardware and external memory.

| Words | Policy | Cells | MHz | Tail µs |
|---|---|---:|---:|---:|
|8|Stream|774|104.00|16.09|
|8|Complete|771|102.88|17.14|
|8|Skip|778|97.81|15.23|
|8|Hybrid|778|101.85|15.48|
|16|Stream|941|86.08|13.81|
|16|Complete|956|85.87|14.59|
|16|Skip|992|67.01|16.15|
|16|Hybrid|985|73.58|14.73|

At sixteen words the skip cycle advantage reverses in estimated time. Stage 499's simpler per-word in-order circuit estimated 10.78 µs with three RAMs at that depth. The comparison uses clock-relative delay draws. No measured system speedup.
