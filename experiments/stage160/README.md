# Stage 160 — Product table read ports

Run `python ports.py` here with Icarus Verilog 12, yowasp-yosys,
yowasp-nextpnr-ice40 and NumPy. Register input and output around
synchronous 15-bit reads. Load the entire table first, then issue reads
on all ports. Sample two clocks later. Check three fills per design
including simultaneous identical addresses and random independent reads.
Logic infers flip-flops and muxes. RAM uses one SB_RAM40_4K per port,
replicating writes. Three HX8K CT256 seeds, 50 MHz target, unconstrained
pins. Values are LC / median estimated MHz.

| K | Ports | Logic | Replicated RAM |
|---|---:|---:|---:|
|16|1|496 / 177.7|42 / 279.9|
|16|2|710 / 174.5|61 / 279.9|
|16|4|1138 / 170.6|99 / 279.9|
|16|8|1994 / 175.4|175 / 279.9|
|64|1|1943 / 106.7|46 / 279.9|
|64|2|2834 / 100.7|67 / 279.9|
|64|4|4613 / 104.5|109 / 279.9|
|64|8|Failed placement|193 / 257.2|

The last logic design exhausted placement sites on seed 1. A separate
packing check confirmed 8,165 LC required vs 7,680 available. The script
now checks capacity before routing, records overflow.csv and skips
oversized designs. The other 45 routes are in raw.csv. A single table
fits easily in RAM but replicating 24 groups even twice would exceed
the 32 RAMs. These are isolated reader estimates, not system clocks.
