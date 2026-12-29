# Stage 59 — register-to-register iCE40 placement and routing

Install `yowasp-nextpnr-ice40==0.11.1.0.post826` (nextpnr 0.11.1)
alongside Stage 43's Yosys. Put both commands on PATH. Run
`source ../stage34/env.sh && python route.py && python verify.py`.
Select block zero, row zero, original order for both Stage 56 FFN matrices.
Register all inputs and outputs, synthesize with and without carry mapping,
and place and route for HX8K CT256 at 50 MHz with seeds 1, 2, 3. Allow
timing failures to retain misses. Pins are automatically assigned, with
the expected missing-PCF warning. No board pin or IO delay constraints.

| Matrix | Width | Carry allowed | Packed logic cells | Median estimated MHz |
|---|---|---|---:|---:|
|pack|fixed|no|560|60.82|
|pack|fixed|yes|543|64.21|
|pack|sized|no|543|66.14|
|pack|sized|yes|535|76.68|
|down|fixed|no|418|61.95|
|down|fixed|yes|378|79.63|
|down|sized|no|415|65.86|
|down|sized|yes|366|74.37|

Allowing dedicated carry reduced packed cells and increased median Fmax
for each of these four matched pairs. Explicit sizing with carry reduced
cells on both rows but lowered median Fmax on down by 6.6%. The 24 estimates
cover two small arithmetic circuits only. Fmax is nextpnr's reported
register-to-register estimate. No physical timing or power measurement.
The independent verification script rebuilds the eight synthesis netlists
and checks 1024 random vectors, both extrema and zero per design. It models
the positive-edge DFFs, LUTs and carry cells before routing. Input sampled
at edge t produces output after edge t+1.

The first verification attempt stopped on a Yosys $scopeinfo hierarchy
annotation. The simulator now ignores only that metadata cell type.
All eight rebuilt circuits then passed the vector comparisons.
