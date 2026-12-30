# Stage 531 — Keep external delays fixed in nanoseconds

Source `../stage34/env.sh` in each stage directory. Run `python time531.py` then `python report531.py 531`. Use all six internal frequency estimates per design from Stages 528 and 530. For each offered word wait 0, 10, 20 or 30 ns before acceptance, then schedule a response after 30 ns or a long delay. Round each interval separately up to whole clocks. One response can return per cycle, breaking equal sampled deadlines by acceptance order. Use the same word draws as Stage 522, seeds 83–98, 16 long reads among 256. Gaps are cycles. The batch covers 64 jobs.

Median estimated µs pooled over 96 placement and memory seed combinations per cell. Entries are balanced / late on 0 / late on 1. All three rows defer refill. Both includes a three-word lead bound and parallel request valid.

| Policy | 320 ns | 640 ns | 960 ns | 1280 ns |
|---|---|---|---|---|
|wait_strict|9.525 / 9.511 / 9.504|10.479 / 10.285 / 10.354|13.146 / 13.171 / 13.260|16.021 / 16.064 / 16.158|
|wait_bypass|9.770 / 9.765 / 9.749|10.132 / 10.743 / 10.763|11.308 / 13.211 / 13.243|13.059 / 15.771 / 15.853|
|both|9.743 / 9.715 / 9.715|10.326 / 10.251 / 10.224|12.465 / 12.980 / 12.943|15.144 / 15.899 / 15.893|

Stage 530's strict lead survives at 320 ns. At 640 and 960 ns bypass leads for balanced delays and both leads under skew. At 1280 ns bypass leads all three. These are small synthetic samples with reused seeds. The original strict, base, parallel and defer controls are also in raw.csv. Unlike Stage 530, each placement is simulated before pooling. Both the memory assumptions and aggregation changed. Internal path estimates exclude board timing, clock crossing and physical memory contention.
