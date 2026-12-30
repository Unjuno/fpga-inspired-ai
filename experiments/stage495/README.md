# Stage 495 — Hold out three placements for service prediction

Run `python hold495.py` then `python report495.py`. Route head 116 on HX8K CT256 with automatic pins and seeds 4–6. Include the original compact queue with R=1 and all four alternatives. Values are medians over three placements.

| Design | Cells | Registered cells | Internal MHz | Routing records |
|---|---:|---:|---:|---:|
| Compact |666|314|88.90|7507|
| Direct |616|308|93.52|7244|
| Revise |616|309|98.62|7334|
| Lock |618|309|98.62|7227|
| Timer |626|314|109.09|7358|

The timer beats revise on each placement at a cost of ten cells. Lock's first-batch frequency lead vanishes while its order changes remain. All timer critical paths run from the availability register to queue storage. No external operand memory path, board timing or measured application throughput is included.
