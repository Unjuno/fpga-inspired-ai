# Stage 439 — Zero masks in the integer output projection

Test head projection on fixed hidden states from dense greedy generation.
Use the Stage 350 AVX-512 CPU environment here to regenerate 439 and 440.

```sh
source ../stage34/env.sh
python sparse439.py
```

Take the first 16 Stage 352 prompts of each of blocks 0–3, 32 predictions
per prompt and integer heads 116–118 on the same backbone. Compare the
baseline rollout to Stage 350. Transpose each group of sixteen four-term
integer projections to share one input broadcast. Verify every projected
table entry with independent Torch integer arithmetic before scoring.

| Mode | Rule | Nominal products removed | ID changes / 6144 |
|---|---|---:|---:|
| base | Original scalar source | 0% | 0 |
| vec | Transpose only | 0% | 0 |
| x0 | Skip zero input broadcasts | 0.91% | 0 |
| w0 | Mask zero weights | 6.25% | 0 |
| both | Both zero rules | 7.08% | 0 |
| x1 | Drop input magnitude ≤1 | 2.63% | 30 |
| x4 | Drop input magnitude ≤4 | 8.62% | 186 |
| w1 | Skip zero inputs and mask weight magnitude ≤1 | 17.69% | 139 |

Thresholds apply after quantization. Each position has 1,536 nominal
products. The vectors column counts retained 16-element broadcasts.
AVX-512 masks suppress contributions within a vector. They do not establish
how many physical multipliers switch. All exact variants matched every
table entry. ID changes describe deviation from baseline, not task accuracy.
