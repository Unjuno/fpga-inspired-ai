# Archive restoration and integrity audit — 2026-12-29

Scope: recover exact artifacts from the user's Library and existing repository objects, keeping all previously published versions in history. This is an integrity audit, not a new experimental run. Main before restoration: `9e11a7bbd1c9e52244b934fe434032a273c3661a`.

## Recovered original archives

| Stage | Exact original archive | SHA-256 | Verification |
|---|---|---|---|
| 18 | experiments/stage18/stage18_fpga_eda_research.zip | 86d7466ed1cd149c034af8a9645b0f1c762985cc61f41f9dbcc36ed45242c46d | ZIP CRC; 99 original entries; 98 manifest checks |
| 33R | experiments/stage33r/measurements.tar.gz | 5017a95810aa409b984187857697d85977da15feef1039d093adfb3a140c48d4 | Original archive hash; 216 payload checks |
| 33R | experiments/stage33r/full_reproduction.tar.gz | db123b7f1c50b158461a9092243104343a74d19f3fb8b92ef3d04536af471505 | Original archive hash; 236 payload checks |
| 34 | experiments/stage34/stage34_verified.zip | 217a004c00e5ee70f30c41ce362447d3c8578b1636e13a003a5294372dc42459 | ZIP CRC; 1246 entries; 1245 payload checks |

Stage 34: all 1155 valid raw run JSONs, implementation, audit scripts, original frozen predictor and corrected predictor, inputs, summaries and checksums are included. No additional training was performed. The package does not contain discarded wrong-route trial binaries or all optimizer state binaries; these are not being reconstructed.

Stage 18: 70 entries were already byte-identical, 26 missing entries restored, three differing CSVs retained at their existing paths and exact original bytes placed in original_archive_files/. Original ZIP preserved.

Stage 33R: all original payloads transferred; existing README.md and driver.py differ from archived versions, so the exact archived variants live in original_archive_files/ while the prior published versions stay at their original paths. For bitwise archive verification, extract the exact tarballs into a clean directory and verify their internal manifests. The recovered files include all 63 valid run JSONs and original input tensors. Individual final-state binaries were not archived.

## Other historical stages

| Stage | Status |
|---|---|
| 01–14 | All 458 files verified against root archive_manifest.json. Stage14 dense_168_1401.pt reconstructed exactly from existing five parts and now mirrored as a single file, SHA-256 b9275e58dafdd6a232302368bccc3c56f61e010ebcc5b5867bc9c0c72124b079. Original parts retained. |
| 15 | Existing code, checkpoints, raw CSVs, README and protocol present; no full original per-file manifest verified in this audit. |
| 16 | 43 entries in archive_manifest.json verified. |
| 17 | RECOVERY.md only; original source, measurements, environment and checkpoints unavailable. GitHub does not resolve historical short commit 918072d. |
| 19–20 | Existing code, protocol and measurement records retained; no independent original full archive hash established in this audit. |
| 21–22 | Existing archives retained; Stage21 seven external payload SHA-256 values checked; Stage22 archive SHA-256 matches its recorded digest. |
| 23 | results.json and manifest.json already present, exact known Git blobs 0bec78d5eebed319188bf8463625572008f28bb0 and 8eb030bb28740fb6e3bdf001b3b3c3bb04c2a402. |
| 24–28 | Existing measurement archives verified using internal SHA256SUMS (22, 19, 24, 38, 52 entries). |
| 29 | Original measurements archive SHA-256 34bf736086a9acb5a116e992af7c886482dce5b36e588f717506cf5d37dcc4e7 verified, 41 payload checks. Source work/ now extracted directly from archived original, checkpoint recovered from Stage18 and hash verified. Original full_reproduction.tar.gz (af222c8b8755808e7cca035e38ff58dab6b34cc8df7d4cea54452f1f1f7adda5) not located; restored dependencies do not assert identical archive byte stream. |
| 30 | Original measurements.tar.gz absent (expected 1c6edd925d0a4213f6627d0e4e9c77bd879404d399292a6021f2327a3e5792c6, Git blob 4f2e4799098c99d7ab4587162d01978d3d293ac1). Both historical chunk sets were unavailable; Git blob not found. Existing bench/report/CSV retained. Exact Stage29 base and work/ now restored for reruns; Stage30 original raw seed JSONs/logs and full aggregation archive still missing. |
| 31 | Original archive internal checksum 85 payload entries verified. Stage29 dependency source and checkpoint recovered in reproduction/. |
| 32 | Original measurement archive external checksum 347 entries verified. All 10 dependency Git hashes verified in restored reproduction/. Original full_reproduction.tar.gz and Stage32 exact input tensors not located; no claim of independent replay. |
| 33 (distinct from 33R) | Original measurements and working tree not recovered. Do not substitute 33R data. |
| 33R–34 | Exact original archived payloads recovered as described above. |

For older stages without a complete original manifest, the existence of files is not a proof of completeness. New archive recovery does not establish reproducibility, method superiority, unknown-shape generalization, long training stability, or GPU/FPGA performance.

## Reaggregation and verification

Stage34: extract stage34_verified.zip into an empty working directory, run sha256sum -c SHA256SUMS, then python checks.py, python storage.py, python evaluate.py, python robustness.py. The initial frozen variant and post-audit corrected implementation are both retained; see instructions.md. Avoid running training or loading pickle data merely to verify archive hashes.

Stage33R: extract full_reproduction.tar.gz in a clean directory, then sha256sum -c full_SHA256SUMS; extract measurements.tar.gz separately and check measurements_SHA256SUMS. Refer to archived README.md and protocols for original run conditions.

Stage29–32: recovered dependencies are original bytes from the Stage29 measurements archive and Stage18 checkpoint. The new source paths enable rerun preparation but do not establish bitwise reproduction of absent original run records. Exact installed Python package descriptions and hardware may differ.

No historical result was modified or regenerated to fill a missing measurement.
