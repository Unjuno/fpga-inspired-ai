# Stage 511 — Route distributed selection and a shared arithmetic context

Run `python price511.py` with Stage 505 tools. Route head 116 on HX8K CT256, seeds 4–6, automatic pins. All variants use two RAMs. Estimate time using median cycles from Stage 509 divided by median internal MHz.

| Words | Policy | Cells | MHz | Tail µs |
|---|---|---:|---:|---:|
|8|First|789|82.69|17.63|
|8|Full|798|79.69|19.61|
|8|Prefer|788|77.53|18.67|
|16|First|880|69.33|17.14|
|16|Full|883|68.93|16.67|
|16|Prefer|892|69.84|16.30|

Sixteen-word prefer saves 100 cells versus Stage 505 skip but estimates slightly slower (16.30 vs 16.15 µs). Both allow cross-flow reordering. Local selection restricts bypass within each flow.
