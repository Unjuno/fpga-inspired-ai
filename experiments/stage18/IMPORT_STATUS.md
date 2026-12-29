# Stage 18 archive import status

Stage 18 was originally run offline. The subsequent import recovered all six source files (five Python files and C++ kernel), protocols, 75 quality rows, 120 candidate rows, 105 local error rows, 8,850 raw timings, 145 audit rows, profiler data, all five corpus manifests, and environment metadata. These are measurements from the original run, not a new rerun. Original ZIP SHA-256: 86d7466ed1cd149c034af8a9645b0f1c762985cc61f41f9dbcc36ed45242c46d.

73 of the original 99 archive files are now in the repository. Of those, 70 match the original Git blob hashes; the following text exports differ in byte representation: quality_summary.csv, route_profile.csv, timing_summary.csv. Regenerate the derived tables using summarize.py and the original raw data.

Not yet mirrored (26 original files): dense_1801.pt and obs_refit_12_1801.pt, vocab.json, archive_manifest.json, exit_1801..1805, precision_exit_1801..1805, run_1801..1805.log, precision_run_1801..1805.log, stream.log, route_profile.log. Original checkpoints have Git blob hashes 67fab20926f83d3b4a6782f19ad6f435b5d38584 and 58ebe1f8289b60ad0adfe53cfb3abe425e3b96e9. The source can regenerate weights with the recorded environment and corpus; bitwise regeneration is not claimed. No full ZIP or binary weights have been published. Stage 17 original source/results remain unavailable. See Stage 19 for the new preregistered benchmark and results.

## Restoration update (2026-12-29)

The complete original ZIP is now mirrored with the recorded SHA-256. All 26 missing entries were restored. The three differing CSV originals are preserved under original_archive_files/, and the existing exports remain unchanged. See [restoration audit](../../RESTORATION_STATUS_20261229.md).
