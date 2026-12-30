# Stage 451 — Route both endpoints of a coded link

Run `python link451.py` after Stage 450 with Stage 446 tools. Generate XOR expressions for the forward and inverse maps from single-bit inputs. Check each expression on the entire field domain and use Icarus to compare the exposed registered link and recovered output against 24,576 words from seed 116 block 0. All five plain variants passed. Input, link and output each have a register bank. No inversion flags here.

| Map | HX8K cells | Median internal MHz |
|---|---:|---:|
| Binary |97|626.57|
| Gray |109|379.94|
| XOR2 |98|626.57|
| XOR3 |110|364.43|
| Full |112|390.32|

Stage 446 routing setup, three placements and automatic pins. Packed logic cells can contain registers and LUTs. One extra cell for XOR2 does not imply a single XOR gate. Its slowest estimate was 449.24 MHz. This isolated pipeline excludes board constraints, the consuming head and any physical link load. No end-to-end clock claim.
