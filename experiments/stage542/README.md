# Stage 542 — Route four startup guards

Run `python arm542.py` with Stage 525 tools. Add a sticky armed bit to Stage 536 and hold its drought counter at zero until armed. Use head 116, depth 16, HX8K CT256 and placements 7–12.

| Trigger | Threshold | Cells | Registers | Median MHz |
|---|---:|---:|---:|---:|
|Response|8|879|430|109.22|
|Pop|8|874|429|106.82|
|Response|16|879|431|109.56|
|Pop|16|878|430|109.38|

The mapped register count rises by one for response and stays level for pop versus Stage 536. Internal clock estimates vary by placement. Stage 541's 100 MHz is a simulation control, and response 8 placement 7 only reaches 99.86 MHz.
