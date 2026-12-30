# Stage 523 — Does the credit counter pay for itself?

Run `python route523.py` then `python report523.py`. Same setup as Stage 518, reusing its strict and unlimited measurements. Head 116, placements 4–6, two RAMs each. Depth 16 estimates divide Stage 522 median cycles by median internal MHz.

| Policy | Cells | MHz | Even µs | Late on 0 µs | Late on 1 µs |
|---|---:|---:|---:|---:|---:|
|Strict|850|90.67|11.85|11.73|11.77|
|Unlimited|853|86.50|12.21|12.93|13.01|
|3|862|86.50|12.28|12.25|12.21|
|6|866|88.15|12.00|12.10|12.04|

Neither limit beats strict in estimated time. At a common clock the Stage 522 cycle comparison applies. Three placements provide limited timing evidence, especially for limit six with 78.47–88.43 MHz. Depth eight uses 775 and 782 cells respectively for limits three and six. Delays are specified in cycles and no board measurements are included.
