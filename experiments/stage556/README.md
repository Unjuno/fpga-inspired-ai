# Stage 556 — Learn a binary bottleneck inside four-input token tables

From each Stage 556–561 directory source `../stage34/env.sh`. Run `python lut556.py`, and after Stages 557–559 run `python ../stage560/report560.py`. PyTorch CPU, one thread per training worker. No Transformer checkpoint is used. This is a new four-token language model inspired by Ashenhurst–Curtis functional decomposition. The output of each table is real valued.

Use the archived Stage 352 technical text for training (573 × 92 overlapping targets), Stage 329 for earlier documents and Stage 364 for later ones. Slide a five-token window inside each 96-token row without crossing rows. Predict the fifth token over 2048 IDs from the first four. The snapshots share vocabulary, subject matter and code templates. Stage 560 measures exact overlap.

Each of 64 channels reads the same token embedding coordinate at four positions. A flat table has 16 scalars per channel. Bound maps the two oldest positions to one bit with four learned entries, then looks up one of eight output scalars using this bit and the two newer inputs. Frozen fixes the inner table at initialization. Hard uses sign bits with sigmoid surrogate gradients. Soft interpolates with independent sigmoid probabilities, including the inner selector. Soft outputs are mixtures and do not implement one-bit inference. All variants use a dense learned output layer.

For each seed 201–206 initialize the flat table by expanding the paired decomposition, then optimize it freely. Share embedding, readout initialization and minibatch indices. AdamW, learning rate 0.025, weight decay 0.01, 400 updates of 128 samples with replacement, no early stopping. Report mean next-token NLL in nats and top-1 fraction over seeds. No learning rate tuning per architecture. The evaluation corpora have been used in earlier repository experiments.

| Mode | Table | 329 NLL | 329 top-1 | 364 NLL | 364 top-1 |
|---|---|---:|---:|---:|---:|
|Hard|Flat|2.8680|.3976|2.7237|.4169|
|Hard|Bound|2.8479|.3908|2.7084|.4099|
|Hard|Frozen|2.8703|.3924|2.7231|.4122|
|Soft|Flat|2.6206|.4409|2.4732|.4614|
|Soft|Bound|2.6505|.4240|2.5013|.4455|
|Soft|Frozen|2.6638|.4183|2.5140|.4396|

Hard bound modestly reduces NLL versus flat while losing top-1 accuracy. Soft flat leads both metrics here. Bound reduces trainable table scalars from 1024 to 768, but total parameters only fall from 265216 to 264960. Training expands the tables for differentiation. No area or speed claim follows.
