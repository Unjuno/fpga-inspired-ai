# Stage 528 — Check path changes on six fresh placements

Run `python hold528.py`. Route head 116, depth 16 on iCE40 HX8K CT256 with placements 7–12 and automatic pins. Use the Stage 522 and 526 medians for the same synthetic memory seeds. Divide median cycles by median internal MHz. These placements are new, the delay samples are reused.

| Policy | Cells | MHz | Even µs | Late on 0 µs | Late on 1 µs |
|---|---:|---:|---:|---:|---:|
|Strict|850|92.91|11.56|11.45|11.49|
|Limit three|862|82.77|12.84|12.80|12.76|
|Parallel|859|87.13|12.19|12.16|12.12|
|Defer|867|105.95|10.08|10.03|10.03|
|Both|861|107.51|9.94|9.88|9.88|

Both saves about 23% in estimated batch time against the original limit-three design. The minimum MHz for both (104.16) exceeds the maximum for the original limit three (87.57). The smaller difference between both and defer is uncertain given routing variability. Stage 530 applies the scheduling change to strict as well.
