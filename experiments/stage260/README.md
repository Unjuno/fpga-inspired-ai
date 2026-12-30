# 260 — Delay-line qualification and cooldown RTL

Extend Stage 253's depth-six parallel scan. At each length a sticky
first-match bit propagates through a shift register. Once mature, another
match qualifies that length. Optional cooldown suppresses subsequent
updates for gap minus one cycles after an accepted match. The length-two
fallback still needs only one match.

Icarus verified 20,576 reference-history queries per design including
both IDs, counts and completion at 64 clocks. All have 6,942 hits and
one RAM. Median estimated MHz across three unconstrained HX8K CT256
routes. These standalone results exclude neural scoring and board tests.

|Mode|Two candidates|Cells|MHz|
|---|---:|---:|---:|
|all_context|2793|702|92.82|
|old_context|1794|709|84.53|
|all_transition|2799|699|95.30|
|old_transition|1137|726|89.31|

Stage 253 used 680 cells at 94.17 MHz. The context gate adds 22 cells.
Cooldown cuts candidate pairs but a change of scan type can also change
the emitted ID. See Stage 259 for the generation tradeoff.

```sh
source ../stage34/env.sh  # Stage 200 tools
for m in all_context old_context all_transition old_transition; do python verify_spacing.py "$m"; done
python verify_spacing.py
```
