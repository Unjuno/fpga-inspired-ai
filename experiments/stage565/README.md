# Stage 565 — Override the mixer on confident count predictions

Run the Stage 562 scripts. Start with the level 4 count selector. If the maximum count probability reaches policy/16, return counts alone. Otherwise retain the learned weight. These thresholds form an exploratory sweep. The 16/16 case reproduces Stage 563 since smoothing keeps the maximum below one.

| Threshold | 329 NLL | Skip | 364 NLL | Skip |
|---|---:|---:|---:|---:|
|4/16|2.2580|.887|2.2379|.902|
|8/16|2.1828|.683|2.1635|.719|
|10/16|2.1488|.573|2.1240|.612|
|12/16|2.1311|.501|2.1040|.526|
|14/16|2.1038|.330|2.0636|.318|
|15/16|2.0927|.272|2.0557|.259|
|16/16|2.0805|.007|2.0426|.008|

At 14/16 the override still beats the Stage 562 tuned constant on average NLL. At 15/16 the simpler Stage 564 level 2 count policy gives slightly lower mean loss and skips slightly more on both sets.
