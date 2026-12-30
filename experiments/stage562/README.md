# Stage 562 — Calibrate a token expert mixer on separate documents

Source `../stage34/env.sh` from each Stage 562–567 directory. From Stage 562 run the following with an empty scratch directory. The first script retrains six networks and creates reusable per-example caches. The second writes raw.csv for Stages 562–565.

```sh
python cache562.py /tmp/gates562
python gates562.py /tmp/gates562
python ../stage565/report565.py
```

Split the Stage 352 archive by source stage. Train both the Stage 556 soft flat model and Stage 560 count dictionary on 327–342 (39468 targets). Fit mixture weights on 343–346 (13248 targets). Retain the 400-update schedule and seeds 201–206. Evaluate on 329 and 364 archives only after fitting. These are archive identifiers. Their source ranges are 321–326 and 347–358 respectively. The corpora share templates and have been used in earlier experiments. The smaller training set changes the Stage 561 baseline.

Each mixture uses probability weight w/16 for counts and the remainder for the network. Cache NLL and top-1 hits for all 17 choices. Tune a single constant by minimum calibration NLL. All ties choose the smaller count weight. Report seed means in nats and accuracy fractions.

| Policy | 329 NLL | Top-1 | 364 NLL | Top-1 |
|---|---:|---:|---:|---:|
|Neural|2.6545|.4388|2.6245|.4396|
|Counts|2.3174|.5758|2.2789|.5818|
|Half|2.1346|.5732|2.0939|.5753|
|Tuned|2.1156|.5787|2.0745|.5816|

Tuning the constant improves mean loss over equal weights on both sets. The following stages vary the weight per context. The table column lists all 16 weights in address order. A constant repeats the same entry.

Run `python test562.py` to check address bit order, thresholds, empty-bin behavior and independence of pre-network gates from neural confidence and agreement.
