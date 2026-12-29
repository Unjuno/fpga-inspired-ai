# Stage 83 — fixed wire budget and incomplete final beats

Run `source ../stage34/env.sh && python wires.py` under Stage 80 conditions.
Reserve eight wires per plain byte or nine with inversion. Use as many
whole lanes as fit. Start each 48-byte token on a fresh beat, leave
unused lanes at their previous values, and reset history per sequence.
No lane reassignment. Count all beats including initial loads, but
exclude initial transitions. Flags contribute to the inverted totals.

| Wires | Plain beats/token | Inverted beats/token | Plain changes | Inverted changes |
|---:|---:|---:|---:|---:|
|32|12|16|46165809|36849218|
|36|12|12|46165809|36852978|
|64|6|7|46067086|37117418|
|72|6|6|45839992|37045926|
|128|3|4|45880281|37216257|
|144|3|3|46031128|37073527|

Two's complement results per layer and tensor for beats, pooled evaluation
totals for changes. At 64 wires, 19.4% fewer transitions cost 16.7% more
beats. At 72 wires the final partially used plain beat absorbs the penalty.
With inversion, Gray has slightly more changes than two's complement at
all six budgets, reversing Stage 80's parallel ordering. No address, clock,
idle control, hardware encoding or capacitance cost included.
