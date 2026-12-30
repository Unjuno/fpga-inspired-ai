# Stage 472 — Register the parity decoder after splitting multiplication

Run `python decode472.py` with Stage 471 tools, then `python report472.py` for Stages 469–472. Freeze K=3 from Stage 470. Insert a 32-bit decoded register and aligned valid, first and last flags before the gated MAC. Replay 32 native positions per head with deterministic bubbles for both architectures, checking sums and valid timing. All six runs passed. Route with placement seeds 4–6. These seeds are separate from split selection and have matched original circuits from Stage 466.

| Architecture | Median cells | Median estimated MHz | Edges from last beat to result |
|---|---:|---:|---:|
| Original (466) |825|109.806|4|
| Split3 |767|127.486|5|
| Split3 with registered decode |791|143.493|6|

Adding the decode register improves estimated frequency in 9/9 split comparisons, with paired median +20.504 MHz, +24 cells and +217 routing records. No reported critical path now starts on the coded bus.

Relative to the original circuit, the median paired frequency ratio is 1.3375 and the median paired cell change is −34. At a common clock the first result takes nine rising-edge intervals from first input capture versus seven originally. At each design's own estimated internal limit the median paired first-result time ratio is 0.9613 (7/9 faster), using nine divided by seven times the inverse frequency ratio. The frequency ratio models steady throughput with uninterrupted input. No board timing, memory stalls or measured application speedup are included.
