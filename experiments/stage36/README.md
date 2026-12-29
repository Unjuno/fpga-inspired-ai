# Stage 36 — phase-aware periodic checkpoint placement

Run `python phase.py` here with the [Stage 35](../stage35/README.md)
environment. Same network, memory accounting, optimizer and lexicographic
objective. Repeat with seeds 5–14, testing all initial offsets 1 through
stride for each periodic stride 1–9. No tuning on accuracy. Raw CSV contains
180 jobs, including repeated realizations when policies coincide.

| Shape | KiB | Replay MAC/sample periodic / shifted / exhaustive | Median ms/update in same order |
|---|---:|---|---|
| mixed |96|18432 / 18432 / 12288|.651 / .636 / .614|
| mixed |160|18432 / 18432 / 14336|.551 / .558 / .564|
| mixed |224|18432 / 18432 / 6144|.560 / .555 / .513|
| uniform |96|16384 / 16384 / 12288|.584 / .586 / .576|
| uniform |160|16384 / 16384 / 16384|.481 / .488 / .478|
| uniform |224|16384 / 16384 / 8192|.483 / .474 / .449|

Changing phase alone never reduced replay here. Exhaustive search reduced
replay in five cells but lost on median time at mixed 160. All policies used
microbatch 64 at 96 KiB and 128 otherwise. Within each shape and seed all
accuracies matched. Largest final weight deviation from full storage was
5.97e-7 or less. CPU clocks uncontrolled, splits overlap, no hardware timing claim.
