# Stage 446 — Route operand isolation variants

Run `python route446.py` with Stage 445 setup and Stage 206 Yosys and nextpnr tools. HX8K CT256, automatic pin placement, 50 MHz target, seeds 1–3. No RAM. These are routed internal estimates with no board timing constraints.

| Detection | Logic cells | Median MHz |
|---|---:|---:|
| None |599|106.929|
| Input |659|102.114|
| Weight |703|112.575|
| Either |708|108.143|

All isolation options cost area. Three placements offer little evidence for a frequency advantage.
