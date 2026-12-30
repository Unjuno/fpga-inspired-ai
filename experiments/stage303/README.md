# Stage 303 — Beat-local constant packing

Permute each eight-byte beat and its thresholds together before Stage 297 pairs. Rank sorts thresholds within each beat. Shuffle uses NumPy seed 303. Match keeps beat zero fixed and exhaustively checks 8! assignments on each subsequent beat. Charge one per lane and biased two-bit constant field unseen in that lane so far. Break ties lexicographically. The search is greedy across beats. layout.csv records original channel IDs.

A common permutation preserves tag Hamming distances and tie order. Assume the producer supplies the selected order for free. Stage 304 charges for it. Original pairwise baselines are 319 cells for floor4, 312 for floorchannel, 316 for nearchannel and 363 for exact.

Stage 292 Icarus verification checks 2048 beats and 403 queries over a signed byte sweep and random data. Five cycles per query. Cells and median estimated MHz from three HX8K CT256 routes per mode. Use Stage 200 tools. No physical board or normalization logic.

Mode | Cells | Median MHz
--- | --- | ---
floor4_rank | 309 | 107.94
floor4_match | 313 | 110.79
floor4_shuffle | 320 | 110.79
floorchannel_rank | 307 | 110.52
floorchannel_match | 304 | 109.43
floorchannel_shuffle | 313 | 110.4
nearchannel_rank | 310 | 108.19
nearchannel_match | 307 | 107.14
nearchannel_shuffle | 316 | 110.79
exact_rank | 353 | 110.11
exact_match | 349 | 110.79
exact_shuffle | 358 | 106.26

Matching saves 14 cells over original order for exact thresholds and eight for floorchannel. Rank costs four fewer cells than matching for floor4.

Run here with Bash.

```bash
source ../stage34/env.sh
for m in floor4_rank floor4_match floor4_shuffle floorchannel_rank floorchannel_match floorchannel_shuffle nearchannel_rank nearchannel_match nearchannel_shuffle exact_rank exact_match exact_shuffle
do
    python packing303.py "$m"
done
python packing303.py
python ../stage293/summary.py 303
```
