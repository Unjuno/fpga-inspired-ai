# Stage 559 — Verify the two-level lookup and measure thresholding loss

Run `python pack559.py` and `python test559.py`. Retrain the Stage 556 bound model for split 0123 with the same six seeds. Verify identical initial logits on the first 128 training examples for flat, bound and frozen within each seed and mode. For each trained model threshold both embedding and inner table at zero. Check all selector rows and compare every evaluation feature exactly to the expanded hard table. The separate packing test covers all sixteen two-input masks, sixteen input patterns and six splits using packed bytes.

| Training | 329 hard NLL | Top-1 | 364 hard NLL | Top-1 |
|---|---:|---:|---:|---:|
|Hard|2.8479|.3908|2.7084|.4099|
|Soft|5.3121|.2643|5.2296|.2498|

Direct thresholding after soft training damages predictions substantially. Even the hard-trained models average 6.67 constant selectors out of 64. Flips compare soft and hard evaluation of the same parameters.

A packed hard model needs 16384 embedding bytes, 32 selector bytes and 2048 outer-table bytes at FP32, versus 4096 table bytes for flat. The FP32 readout adds 532480 bytes either way. These are payload sizes. The evaluation widens indices for PyTorch. The test packs signs and selectors in little-bit order. No physical resource or latency measurement.
