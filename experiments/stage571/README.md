# Stage 571 — Verify suffix lookup and writable output isolation

Run `python check571.py` and after Stage 573 run `python report571.py` for the timing summaries. Domain 0 tests all 27865 suffixes, including the empty suffix. Left-pad each short key with a token absent from the one-token keys and check that longest-match lookup returns exactly that key. Also check all evaluation contexts from Stages 329 and 364. Test both gate configurations.

All FP64 count distributions and weights equal direct interpolation. Zeroing a returned batch and repeating the lookup leaves the stored distribution intact. Array payload is 457208920 bytes (436.03 MiB), including three eight-byte metadata fields per row. This excludes the Python index, training counts, process overhead, neural model and temporary buffers. It is too large to assume on-chip storage on the earlier HX8K target.
