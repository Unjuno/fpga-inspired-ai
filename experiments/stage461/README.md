# Stage 461 — Trace logical registers through HX8K routing

Use the Stage 455 environment and Stage 460 starts.csv. In each stage directory source `../stage34/env.sh`. Run `python route461.py`. Freeze the best-of-ten calibration order and full parity code per head. Route the Stage 455 gated design for nextpnr seeds 1–3 on HX8K CT256 with automatic pins and a 50 MHz target, allowing timing failure.

Match Yosys aliases to routed names, following output ports to internal SB_IO_OUT nets. Require one distinct registered logic-cell output per monitored bit. All nine routes matched 240 bits each (32 raw, 32 encoded, four lanes of 44). Count connected input pins and nextpnr ROUTING wire records per net, including the source. Total monitored fanout is 1,076, 1,060 and 1,075 for heads 116–118 respectively. Routing totals range from 3,752 to 3,936 records.

Each record receives unit weight regardless of length or wire class. These are routing proxies. They exclude downstream combinational activity, physical capacitance, clock power and unmonitored control signals. The exposed bus and sums include routes to automatic output pins.
