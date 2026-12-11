# Original research archive

Stages 01–14 preserve the original 458 files; archive_manifest.json records their byte lengths and SHA-256 digests. All checkpoints are preserved. The 4,294,381-byte stage 14 dense checkpoint was split into five binary parts due to the transport limit. Restore and verify:

```sh
python experiments/stage14/restore_checkpoint.py
python verify_archive.py
```

Keep stages in separate working directories: older scripts use local imports and may require previous checkpoints or original absolute paths. Per-stage READMEs describe the recorded Python, dependencies, hardware and protocols. Adapt paths to your checkout. Use torch.load(..., weights_only=True) wherever compatible. Archive integrity is not independent reproducibility or validation. No new license is assigned by this import; respect upstream licenses.
