# 273 — Search sparse XOR bank addresses

For 32 banks keep the five low ID bits. Each of the six remaining bits
can be unused or XOR into one of five outputs. Enumerate 6^6 wirings.
Limit extra inputs per output to 0, 1, 2 or 3. Every fixed upper ID
pattern permutes the low bits, so all banks have equal size.

On Stage 271 calibration scores, histogram unordered top-N pairs by
ID XOR. For a fixed high-bit difference exactly one low-bit difference
collides. Sum those histogram bins for each wiring and take the first
minimum in lexicographic order. Verify the count by direct comparison.
In taps.csv digits from left to right map bits 5 through 10, zero means
unused and digits 1–5 designate output bits 0–4.

|Top N|Extra inputs|Eligible maps|Earlier skips|Newer skips|
|---|---:|---:|---:|---:|
|Any|0|1|30.54%|27.22%|
|4|1|4051|30.82%|27.83%|
|4|2|32326|30.88%|27.87%|
|8|1|4051|31.43%|28.42%|
|8|2|32326|31.44%|28.42%|
|16|1|4051|30.54%|27.38%|
|16|2|32326|31.36%|28.21%|
|16|3|44626|31.37%|28.20%|

The top-eight objective transfers best among these maps but recovers
only 1.20 percentage points over low on newer text. Direct placement
in Stage 271 recovers 4.56 points. Fewer calibration conflicts do not
guarantee more certificates.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python taps.py "$s"; done
python taps.py
python ../stage271/transfer.py
```
