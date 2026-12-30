# Stage 327 — Comparator input pressure

Revisit all 583 Stage 306 allocations with the same 6144 calibration positions. Keep original byte order. For each physical lane, count data bits that can affect the signed comparison for at least one beat. A biased threshold uses data bit i exactly when the threshold has a nonzero remainder modulo 2^(i+1). The low four bits never contribute under floor2 and floor4.

Add one per beat-address bit per upper two-bit slice when changing that address bit can change the corresponding threshold field. This approximates input demand before LUT factoring. It ignores shared logic, physical location and routing capacity. Minimize the sum and maximize certified scan skips. Keep the earliest ID on identical objective pairs.

ID | Data | Address | Pressure | Skips
--- | --- | --- | --- | ---
270 | 23 | 17 | 40 | 3507
505 | 28 | 21 | 49 | 3510

ID 505 ties the original skip maximum of ID 329 with five fewer input terms. Run here with the Stage 34 environment.

```bash
source ../stage34/env.sh
python pressure327.py
```
