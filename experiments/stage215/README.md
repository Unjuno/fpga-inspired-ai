# Stage 215 — Direct-mapped successor history

Run `source ../stage34/env.sh && python history.py && python report_history.py`.
Use the Stage 189 integer base (128 hot prefixes, weight four). Reset
history at each 96-token window. On target position i, form a key from
the last k already observed targets. Abstain until k targets are
available, excluding the initial context token. Read the table before
recording the current true target. This is teacher-forced evaluation.
The cache has access to earlier tokens in the same window. It does
not span windows or see future tokens.

Index a power-of-two table by the sum of each ID shifted left three
bits per position from oldest to newest, modulo capacity. Compare full
keys and store one successor per slot, replacing on collisions. Confirm
requires two consecutive matching successor writes for the resident
key. Use the cached ID on a match and the base winner otherwise.

| Context | Entries | Confirm | New hits | Lost | Net | New hits on 434 bank IDs |
|---:|---:|---|---:|---:|---:|---:|
|1|256|No|20378|17184|3194|264|
|2|16|No|5829|1043|4786|192|
|2|64|No|12100|2998|9102|369|
|2|256|No|15203|4819|10384|393|
|2|256|Yes|2879|47|2832|63|
|2|2048|No|15999|5033|10966|402|
|3|256|No|10762|2370|8392|222|

All 24 settings are recorded. Counts pool 351,690 targets across
three seeds on the two repeatedly used repository-text datasets.
The two-ID 256-entry configuration trades 582 fewer net hits than
2,048 entries for a table small enough for two block RAMs (Stage 216).
These results do not establish free-running generation performance.

Run `python -m unittest -q` to test prefix-only predictions, collision
eviction and reset of both valid and confirmation state.
