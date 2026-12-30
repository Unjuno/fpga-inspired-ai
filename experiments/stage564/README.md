# Stage 564 — Quantize mixture weights to dyadic grids

Run the Stage 562 scripts. At level L use weights j/2^L including both endpoints. Optimize on each grid separately. The count address illustrates the tradeoff. Endpoint levels come from Stage 563. Skip is the fraction eligible to omit the network.

| Level | Choices | 329 NLL | Skip | 364 NLL | Skip |
|---|---:|---:|---:|---:|---:|
|0|2|2.2813|.721|2.2613|.717|
|1|3|2.1077|.275|2.0657|.266|
|2|5|2.0906|.275|2.0524|.266|
|3|9|2.0817|.043|2.0460|.045|
|4|17|2.0805|.007|2.0426|.008|

Five weights retain lower mean loss than a tuned constant while allowing approximately 27% of neural calls to be skipped. The finer grids spend more neural work on interpolation. See the raw context and joint variants for the other feature sets.
