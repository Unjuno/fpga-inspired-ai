# 289 — Rotate four packed sign tags

Supply eight signs per active clock, least significant byte first.
On each query all four tag registers rotate right by one byte. The
outgoing byte is XORed with the query byte and its population count
added to that tag's distance. Insertions move outgoing bytes toward
older slots. Mark the first insertion in each window, assert last on
the final byte and provide one idle clock for completion. Each full
transaction restores byte alignment. The smallest age breaks ties.

Icarus checks distance, age and completion against Stage 287's stride
selector. Repeat Stage 285's fixed schedule including synthetic ties.
Each variant executes 1,140 queries and 276 insertions. All use zero
block RAM. Median MHz from three unconstrained HX8K CT256 routes.

|Signs|Clocks per transaction|Logic cells|MHz|
|---|---:|---:|---:|
|8|2|199|105.00|
|16|3|231|107.54|
|24|4|263|108.19|
|32|5|295|106.50|
|48|7|359|109.59|
|96|13|551|108.39|

At 96 signs Stage 285 used 97 clocks, 247 cells and one RAM. The new
interface assumes a packed byte is available each clock. Gathering
selected channels, projection tables, scoring and board I/O are outside
the design. These are standalone place-and-route results.

```sh
source ../stage34/env.sh  # Stage 200 tools
for w in 8 16 24 32 48 96; do python verify_rotation.py "$w"; done
python verify_rotation.py
```
