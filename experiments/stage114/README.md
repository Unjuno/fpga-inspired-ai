# Stage 114 — How diverse are the outputs?

Run `source ../stage34/env.sh && python diversity.py` here. Use Stage 112
inputs and original FP32 model. Compare each position with the same ID
as a one-token sequence (context removed and position reset). The final
row per group pools observations, so exclude these rows when summing.

| Group | Input IDs | Top-one IDs | Top-five IDs | Distinct sets | Changed first / set |
|---|---:|---:|---:|---:|---:|
|Text (87840)|663|10|33|162|33466 / 77267|
|Uniform (30720)|2048|13|23|58|439 / 20241|

Only 33 of 2048 possible outputs ever enter the text top five.
The restricted support makes bank placement easier. Context removal
still changes most sets. Uniform input IDs provide limited output diversity.
