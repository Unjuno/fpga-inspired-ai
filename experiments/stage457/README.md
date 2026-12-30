# Stage 457 — When optimizing the link increases MAC activity

Run `python trade457.py` then `python ../stage456/report.py`. For each initial and final Stage 456 schedule refit the code on calibration and verify both evaluation link counts. Count transitions on the raw input register, coded link register and Stage 447 logical MAC signals for the Stage 455 pipeline. All bit changes have equal weight. Ignore pipeline control outside the MAC, selector logic, glitches, loading and any synthesis merging. These model totals are activity proxies. They cannot predict energy directly.

| Schedule, code and gating | Input | Link | MAC | Sum |
|---|---:|---:|---:|---:|
| Identity, binary, dense |2344006|2344006|11364656|16052668|
| Identity start after search, full, dense |2316474|1820402|11370585|15507461|
| Joint before search, full, either-zero |2236637|1887880|10565733|14690250|
| Joint after search, full, either-zero |2290384|1821692|10877114|14989190|

The lowest link activity increases dense MAC changes by 5,929 versus identity. Starting from joint with full coding and gating, the search saves 66,188 link changes but adds 298,940 changes overall. The lowest observed total is the original joint schedule with refitted full coding and gating. A combined calibration objective is the next test.
