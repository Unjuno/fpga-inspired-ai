# Stage 578 — Stress the margin with a maximal rival vote

Run `python stress578.py`. For every Stage 569 suffix row and each of 17 integer weights, put all neural probability on the highest count rival, picking the lowest rival ID on ties. This maximizes the rival advantage over the count winner. Compare the analytical guard against this vote on 473705 row-weight combinations. No certified winner was defeated. At weight 16 two rows tie and use the stored first maximum. Below or at weight eight no row qualifies here.

The independent C++ reducer check samples every 32nd row plus up to 128 ties per weight. All 14809 comparisons agree with dense NumPy argmax. This tests the stored distributions and the specific numeric paths. It is not an exhaustive floating-point equivalence proof.
