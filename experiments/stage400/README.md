# Stage 400 — Stallable dispatch selector on iCE40

Run `python rtl400.py` here with Stage 367's Icarus, yowasp-yosys and
yowasp-nextpnr-ice40 tools on PATH. Requires Stage 399 raw data.

Stream 64 caps in [1,32], one per accepted beat. Accumulate a 12-bit
sum and six-bit extrema. Beat 64 samples the stop flag and four packed
three-bit actions, least significant first in stop, light, wide, heavy
order. IDs 0 through 4 map to bulk, q2, s2, q4, s4. The output holds
while blocked. A retiring selection may coincide with the next first cap.
Invalid cap ranges and partial batch cancellation are outside this test.

Icarus matched Python on 41,849 cycles with 827 blocked cycles. All 512
batches retired, covering 103 stop, 117 light, 116 wide and 176 heavy
decisions. Stimuli include sums 512 and 513, spreads 11 and 12, all
maximum caps, input bubbles and output stalls. Alternate batches use
random table bits to exercise the mux independently of trained values.

Three HX8K CT256 routes used 135 logic cells and zero RAM blocks each.
Estimated maximum clock rates were 72.15, 73.49 and 67.42 MHz against a
50 MHz target. Pins were assigned automatically without a board PCF.
Only the selector was synthesized and routed. The CPU decoder and workers
were not implemented in FPGA logic and no board speedup was measured.
