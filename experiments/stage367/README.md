# Stage 367 — Backpressured batch grant RTL

Implement Stage 365 policy rules in an iCE40 controller for a 16-entry external descriptor FIFO. One push per cycle at most. Ready goes low when full, including a simultaneous grant. The source must retain a blocked request. Grant width includes padding and used counts real entries. The consumer accepts the whole grant or stalls it. Once stalled, width, used and head remain stable while arrivals continue. Flush signals final drain. An external expired flag supplies timeout information.

Icarus compares every cycle to a Python reference with deterministic source bursts, forced downstream stalls, pointer wraps and final drain over 4096 cycles. Expiration uses five cycles of FIFO residence in this stress test. It is independent of the CPU millisecond schedule. All five designs accept and retire 2721 descriptors with matching pointers and counts.

Policy | Cells | Median MHz | Grants | Grant stall cycles | Input blocked cycles
--- | --- | --- | --- | --- | ---
fixed4 | 48 | 147.80 | 681 | 2022 | 1127
fixed8 | 43 | 166.58 | 341 | 1694 | 1208
ready4 | 63 | 105.85 | 1325 | 2605 | 1128
ready8 | 67 | 105.85 | 1322 | 2599 | 1121
wait8 | 67 | 114.60 | 649 | 2020 | 1137

Ready8 costs 24 more cells than fixed8. Timing estimates cover only control logic across three unconstrained HX8K CT256 routes. They exclude storage, timers, the model and physical IO. Use Stage 200 tools.

```bash
source ../stage34/env.sh
for m in fixed4 fixed8 ready4 ready8 wait8
do
    python rtl367.py "$m"
done
python rtl367.py
```
