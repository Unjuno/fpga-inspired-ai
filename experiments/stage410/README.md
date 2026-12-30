# Stage 410 — Streaming lookahead queue with context interlocks

Run `python window410.py` here using the Stage 407 Python environment
and Icarus on PATH. Each item contains a seven-bit request index and
a three-bit context (0–5). Keep one outstanding request per context.
Issue the oldest eligible entry, shift later entries left, and accept
one new tail entry when space is available, including on a full cycle
with an issue. The source holds a blocked item. Incoming entries cannot
issue immediately. Completion makes a context available next cycle.
The consumer must always accept an issue and return one valid completion.

For each depth, simulate 64 cases with 96 requests each from Stage 409.
The scoreboard compares ready, issue and the full issued descriptor every
cycle through drain. All 384 cases passed. Raw cycles exclude reset.
Blocked counts nonempty cycles without an issue. Stalls count cycles
with an input waiting for space. These events can overlap.

| Depth | Phase median cycles | Mixed median cycles |
|---:|---:|---:|
| 1 | 458.5 | 354 |
| 2 | 404.5 | 277 |
| 4 | 353.5 | 221 |
| 8 | 273 | 192 |
| 16 | 214 | 180 |
| 32 | 192 | 178 |

At depth 32 the phase median exceeds Stage 409's ideal 171 cycles by
21 cycles. The window takes time to fill and offers limited choice early
in a stream. Job delays remain synthetic at 3–13 clocks.
