# Stage 349 — Tiled trajectory replay

Use Stage 348 width 96 with all 123 Stage 329 windows and heads 116–118 across the three feedback modes. Run both the native dense head and the final certificate path with shared quantization. Compare both trajectories, then compare the cached predictions and skip bits to Stage 340 over 35,424 positions.

All token IDs and all 20,191 skips agree. No arithmetic identity outside this sample is implied. A first-flip value of −1 means no difference in that window.

```bash
source ../stage34/env.sh
python replay349.py
```
