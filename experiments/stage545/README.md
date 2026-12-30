# Stage 545 — Replay delayed first heads after mapping

Run `python gate545.py` with Stage 502 primitive models. Use seed 99, 1280 ns tail, original even skew, two delayed first heads and 100 MHz sampling. All four head 116 netlists passed external trace checks with two RAMs each. Response 8 and 16 finished in 1400 cycles. Pop 8 and 16 took 1413 and 1421 cycles. The release column is the model prediction. Zero-delay replay checks external behavior and excludes internal flag timing.
