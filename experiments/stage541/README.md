# Stage 541 — Arm the timeout after a reply or a compute pop

Source `../stage34/env.sh` in each directory. Run `python start541.py` then `python ../stage543/report543.py 541`. Compare thresholds eight and sixteen at a hypothetical 100 MHz, using the same 192 noisy trials per mode as Stage 540. Repeat after swapping the two largest sampled delays into the first word of each stream. This preserves the latency histogram and leaves refusal counts in place. Stress labels describe original skew before the swap.

Reset starts immediately. Response and pop count from the cycle after the corresponding first event. Reply and pop record the first cycle after each event, and released records the first unrestricted cycle or zero. Early means released strictly before the first pop edge. This measures startup sensitivity, not an arithmetic error.

| Mode | Ordinary mean µs | Early / 192 | Stress mean µs | Early / 192 |
|---|---:|---:|---:|---:|
|Reset 8|12.1835|116|12.5749|192|
|Response 8|12.1650|4|12.5799|192|
|Pop 8|12.1652|0|12.5418|0|
|Reset 16|12.1380|8|12.5799|192|
|Response 16|12.1323|0|12.5799|192|
|Pop 16|12.1323|0|12.5508|0|

Out-of-order replies can arm the timeout while neither first word is ready. Under stress pop 8 saves 0.0331 µs on average versus reset 8, with 84 wins and 57 losses. Pop 16 averages less time than reset 16 despite 66 wins and 71 losses. Preventing early release does not guarantee faster batches.
