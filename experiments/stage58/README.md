# Stage 58 — map the adder trees to iCE40 primitives

Run `source ../stage34/env.sh && python ice.py` with Stage 43's Yosys
environment. Reuse all Stage 56 vectors, both tree orders and both Stage 57
width choices. Compare synth_ice40 default against -nocarry. Verify mapped
SB_LUT4 and SB_CARRY logic on 2048 seeded random signed-byte vectors,
zero and both extremizers per netlist. All 96 designs passed. Run
`python summarize.py` to check the recorded keys and summarize Stages 58–60.

| Order | Width | LUTs without carry | LUTs with carry | Carry cells |
|---|---|---:|---:|---:|
|Original|Fixed|4656|4649|346|
|Magnitude|Fixed|4640|4624|342|
|Original|Sized|4348|3997|858|
|Magnitude|Sized|4244|4067|820|

Totals over twelve separate designs per row. With carry enabled, explicit
sizing reduces original-order LUT count by 14.0% but carry count rises
from 346 to 858. With sizing, magnitude ordering saves 104 LUTs without
carry yet costs 70 extra LUTs with carry. Dedicated carry and LUTs can
share a logic cell. Adding the counts would misrepresent packed area.
See Stage 59 for actual packing and routing estimates on two examples.
