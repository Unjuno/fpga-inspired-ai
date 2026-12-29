# Stage 70 — saturation and wrap in the full network

Run `source ../stage34/env.sh && python -m unittest -q && python saturate.py`
under Stage 67 conditions. Replace all three down projections, feeding
each layer the changed activations of its predecessors. Use group 16,
nearest even and zero guard bits. Compare saturation after summing in a
wide register, saturation on every update in native group order, and
two's-complement modular wrap. Modular reduction at each step and after
the full sum are equivalent. Each partial product remains wide before
the addition. Tests check cancellation and scalar references.

| Bits | Worst KL final saturation | Each update | Wrap |
|---:|---:|---:|---:|
|15|.00043342|.00043289|.356283|
|16|.000034895|.000034895|.00017436|
|17|.000034812|.000034812|.000034812|
|20|.000034812|.000034812|.000034812|

KL compares with the dense teacher. At 15 bits wrap changed up to 14.45%
of top choices versus 1.46% for final saturation. At 17 and 20 all three
recorded metrics matched per domain across all modes. This alone cannot
establish an absence of intermediate overflows. These CPU simulations
do not estimate saturation hardware timing or area.
