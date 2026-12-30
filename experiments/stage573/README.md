# Stage 573 — Include column expansion in selective inference timing

Run `python time573.py` with Stage 568 prerequisites. Use the Stage 572 compact ROM, restore the full vocabulary by column gather and apply Stage 570 in-place mixing at batch 256. Include expansion in lookup. Each row reports median summed times per archive and median paired full/sparse ratio over two passes.

| Policy | 329 full / sparse ms | Ratio | 364 full / sparse ms | Ratio |
|---|---:|---:|---:|---:|
|Five weights|467.3 / 390.6|1.197×|1273.7 / 1054.0|1.208×|
|8/16 override|470.8 / 233.6|2.015×|1435.8 / 667.1|2.152×|

The compact representation saves array storage. Full lookup share is 25.2–26.6% versus 11.5–12.5% with the wide ROM in Stage 570 at batch 256. Absolute selective times are higher here in all four comparisons. The runs are separate and short. The override skips more work at a higher held-out loss. All paired top-1 IDs agreed.
