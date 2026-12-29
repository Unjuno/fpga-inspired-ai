# Artifact status

The exact locally verified measurement archive contains 43 files, SHA-256 `1c6edd925d0a4213f6627d0e4e9c77bd879404d399292a6021f2327a3e5792c6`, Git blob `4f2e4799098c99d7ab4587162d01978d3d293ac1`. All five summary/paired/audit CSVs and README were matched against local Git blob hashes. Raw seed JSONs, original logs, dependency bundle and reaggregation source remain in the local archive pending transfer. The archive was extracted and reaggregated independently of the original directory, and all derived files matched byte-for-byte. No new model checkpoint is included. See README.md for the exact checkpoint required.

## Restoration update (2026-12-29)

Exact Stage29 source dependencies and the verified Stage18 checkpoint are now present for reruns (stage29_base.py and work/). The original Stage30 measurements archive remains unavailable. Its raw results must not be replaced with new runs. See [restoration audit](../../RESTORATION_STATUS_20261229.md).
