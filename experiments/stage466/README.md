# Stage 466 — Transfer a fixed spatial split to fresh placements

Run `python holdout466.py` in the Stage 464 environment. Freeze the eight-copy partition from baseline placement 1. Route baseline and modified versions with seeds 4–6, pairing by head and seed. No adjustment to groups after seeing the new coordinates.

| Head | Higher estimated MHz | Fewer routing records |
|---|---:|---:|
|116|3/3|0/3|
|117|1/3|2/3|
|118|1/3|1/3|

Across nine pairs, median differences are +10 logic cells, +85 routing records and +0.714 MHz. Stage 464's median routing reduction reverses and frequency differences vary across heads. A seed controls the random generator but cannot force identical placements after graph changes.
